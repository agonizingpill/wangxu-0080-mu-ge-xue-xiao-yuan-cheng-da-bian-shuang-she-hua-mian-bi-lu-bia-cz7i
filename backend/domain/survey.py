"""Allocate the single supplementary landmark a defense can still measure.

A defense can afford one extra surveyed landmark before rehearsal ends.  The
claim is chosen from points that the *current* affine fit of a camera can
actually see, and is frozen together with the chart/fit that produced it.

Two demands compete for that landmark:

* ``protected_edge`` - a point on the boundary of a protected (no_record)
  seat, placed near the camera frame edge so the clip-edge deviation can be
  quantified.
* ``speaker_marker`` - a point inside a consented speaker seat, chosen where
  the existing chart markers left the largest coverage gap.

The protected edge wins when both are measurable: a misjudged clip edge can
expose a protected seat, which is the failure this review exists to prevent.
The other location is reported back with the evidence that remains missing.
"""
from dataclasses import dataclass
from math import hypot
import numpy as np
from pydantic import BaseModel, Field
from psycopg.types.json import Jsonb

from core.errors import DomainError
from domain import room_book
from domain.calibration import Coordinate

MIN_MARGIN = 0.02          # a point at the very image border cannot be sampled
MIN_MARKER_GAP = 0.02      # only points away from the current chart add evidence
RANSAC_TOLERANCE = 0.033   # same residual threshold used by the affine fit
EDGE_FRACTIONS = (0.25, 0.5, 0.75)
SPEAKER_FRACTIONS = (0.2, 0.5, 0.8)
KINDS = ("protected_edge", "speaker_marker")


class Reading(BaseModel):
    pixel: tuple[Coordinate, Coordinate]
    floor: tuple[Coordinate, Coordinate]
    submitted_chart_code: str | None = Field(default=None, pattern=room_book.Code)


def _transform(fit):
    matrix = np.asarray(fit["analysis"]["transform"], dtype=float)
    if matrix.shape != (2, 3):
        raise DomainError(409, "Camera fit has no usable affine transform")
    return matrix


def to_pixel(matrix, floor):
    """Invert the pixel->floor affine transform."""
    a00, a01, a02 = matrix[0]
    a10, a11, a12 = matrix[1]
    determinant = a00 * a11 - a01 * a10
    if abs(determinant) < 1e-9:
        return None
    dx = floor[0] - a02
    dy = floor[1] - a12
    return ((a11 * dx - a01 * dy) / determinant, (-a10 * dx + a00 * dy) / determinant)


def project(matrix, pixel):
    return (matrix[0][0] * pixel[0] + matrix[0][1] * pixel[1] + matrix[0][2],
            matrix[1][0] * pixel[0] + matrix[1][1] * pixel[1] + matrix[1][2])


def current_camera_fit(conn, camera):
    """Return the latest chart of a camera and its newest completed fit."""
    board = conn.execute(
        "SELECT id, camera, chart_code, markers FROM calibration_boards "
        "WHERE camera=%s ORDER BY id DESC LIMIT 1",
        (camera,),
    ).fetchone()
    if board is None:
        return {"board": None, "fit": None, "reason": "no calibration chart captured"}
    fit = conn.execute(
        "SELECT id, board, analysis, input_sha256 FROM camera_fits "
        "WHERE board=%s ORDER BY id DESC LIMIT 1",
        (board["id"],),
    ).fetchone()
    if fit is None:
        return {"board": board, "fit": None,
                "reason": f"latest chart {board['chart_code']} has no completed fit"}
    return {"board": board, "fit": fit, "reason": None}


def _speaker_points(seat):
    return [
        (seat["x0"] + (seat["x1"] - seat["x0"]) * fx,
         seat["y0"] + (seat["y1"] - seat["y0"]) * fy)
        for fx in SPEAKER_FRACTIONS for fy in SPEAKER_FRACTIONS
    ]


def _boundary_points(seat):
    points = []
    for fraction in EDGE_FRACTIONS:
        x = seat["x0"] + (seat["x1"] - seat["x0"]) * fraction
        y = seat["y0"] + (seat["y1"] - seat["y0"]) * fraction
        points.extend([
            (x, seat["y0"]), (x, seat["y1"]),
            (seat["x0"], y), (seat["x1"], y),
        ])
    return points


@dataclass
class Candidate:
    kind: str
    seat: str
    camera: str
    board: int
    fit: int
    chart_code: str
    floor: tuple
    pixel: tuple
    marker_gap: float
    frame_edge_distance: float
    edge_reference: str

    def as_json(self):
        return {
            "kind": self.kind, "seat": self.seat, "camera": self.camera,
            "board": self.board, "fit": self.fit, "chart_code": self.chart_code,
            "floor": [round(v, 6) for v in self.floor],
            "pixel": [round(v, 6) for v in self.pixel],
            "marker_gap": round(self.marker_gap, 6),
            "frame_edge_distance": round(self.frame_edge_distance, 6),
            "edge_reference": self.edge_reference,
        }


def _crop_edge(conn, code, camera):
    """The crop rectangle of the operative plan, if one already exists."""
    plan = conn.execute(
        "SELECT code, ranges FROM recording_plans WHERE defense=%s "
        "ORDER BY (status='approved') DESC, code DESC LIMIT 1",
        (code,),
    ).fetchone()
    if plan is None:
        return None, None
    crop = next((row for row in plan["ranges"] if row["camera"] == camera), None)
    if crop is None:
        return None, None
    return crop["rectangle"], plan["code"]


def _edge_distance(pixel, rectangle):
    """Distance from a pixel to the nearest boundary of the retained crop.

    Points outside the crop are pulled back to the nearest crop edge, which is
    exactly where the accepted frame boundary is being tested.
    """
    if rectangle is None:
        return min(pixel[0], pixel[1], 1 - pixel[0], 1 - pixel[1])
    nearest_x = min(max(pixel[0], rectangle["x0"]), rectangle["x1"])
    nearest_y = min(max(pixel[1], rectangle["y0"]), rectangle["y1"])
    outside = hypot(pixel[0] - nearest_x, pixel[1] - nearest_y)
    if outside:
        return outside
    return min(pixel[0] - rectangle["x0"], rectangle["x1"] - pixel[0],
               pixel[1] - rectangle["y0"], rectangle["y1"] - pixel[1])


def _surveyable(conn, room, code, kind):
    """Enumerate every visible, under-sampled point for one demand."""
    seats = [seat for seat in room["zones"]
             if seat["category"] == ("no_record" if kind == "protected_edge" else "speaker")]
    candidates = []
    reasons = []
    for camera in room["cameras"]:
        state = current_camera_fit(conn, camera["code"])
        if state["fit"] is None:
            reasons.append(f"{camera['code']}: {state['reason']}")
            continue
        matrix = _transform(state["fit"])
        markers = np.asarray([point["pixel"] for point in state["board"]["markers"]], dtype=float)
        rectangle, plan_code = _crop_edge(conn, code, camera["code"])
        edge_reference = f"crop:{plan_code}" if rectangle is not None else "image"
        visible = 0
        sampled = 0
        accepted = 0
        for seat in seats:
            points = (_boundary_points if kind == "protected_edge" else _speaker_points)(seat)
            for floor in points:
                pixel = to_pixel(matrix, floor)
                if pixel is None or not (MIN_MARGIN <= pixel[0] <= 1 - MIN_MARGIN
                                         and MIN_MARGIN <= pixel[1] <= 1 - MIN_MARGIN):
                    continue
                visible += 1
                gap = float(np.min(np.linalg.norm(markers - np.asarray(pixel), axis=1)))
                if gap < MIN_MARKER_GAP:
                    sampled += 1
                    continue
                accepted += 1
                edge_distance = _edge_distance(pixel, rectangle)
                candidates.append(Candidate(
                    kind=kind, seat=seat["code"], camera=camera["code"],
                    board=state["board"]["id"], fit=state["fit"]["id"],
                    chart_code=state["board"]["chart_code"], floor=floor, pixel=pixel,
                    marker_gap=gap, frame_edge_distance=edge_distance,
                    edge_reference=edge_reference))
        if not visible:
            reasons.append(f"{camera['code']}: no {kind} point projects inside the frame")
        elif not accepted and sampled:
            reasons.append(f"{camera['code']}: current chart already samples every visible {kind} point")
    return {
        "kind": kind,
        "seats": sorted(seat["code"] for seat in seats),
        "candidates": candidates,
        "reasons": reasons,
    }


def _best(analysis):
    items = analysis["candidates"]
    if not items:
        return None
    if analysis["kind"] == "protected_edge":
        # Closest protected-seat boundary point to the crop edge: measuring
        # there shows how far the retained frame edge actually deviates.
        return min(items, key=lambda c: (c.frame_edge_distance, c.camera, c.seat, c.floor))
    return max(items, key=lambda c: (c.marker_gap, tuple(-v for v in c.floor), c.camera, c.seat))


NEEDED = {
    "protected_edge": ("A measured point on a protected-seat boundary, visible near the "
                       "frame edge, to quantify how far the clip edge deviates."),
    "speaker_marker": ("A measured point inside the consented speaker seat where the current "
                       "chart markers leave the largest coverage gap."),
}


def _missing(kind, analysis):
    best = _best(analysis)
    if best is not None:
        return {
            "kind": kind,
            "seats": analysis["seats"],
            "missing_evidence": [
                f"The one-landmark budget went to the other location; this {kind} point "
                f"({best.camera} at {best.seat}) is deferred to a later session.",
                NEEDED[kind],
            ],
            "deferred_candidate": best.as_json(),
        }
    return {
        "kind": kind,
        "seats": analysis["seats"],
        "missing_evidence": list(dict.fromkeys(analysis["reasons"] + [NEEDED[kind]])),
        "deferred_candidate": None,
    }


def _evidence(conn, room, code):
    analyses = {kind: _surveyable(conn, room, code, kind) for kind in KINDS}
    chosen_kind = next((kind for kind in ("protected_edge", "speaker_marker")
                        if _best(analyses[kind])), None)
    if chosen_kind is None:
        detail = "; ".join(f"{kind}: {', '.join(analyses[kind]['reasons']) or 'no point'}"
                           for kind in KINDS)
        raise DomainError(409, f"No testable survey landmark for {code}: {detail}")
    chosen = _best(analyses[chosen_kind])
    other_kind = "speaker_marker" if chosen_kind == "protected_edge" else "protected_edge"
    return chosen, _missing(other_kind, analyses[other_kind])


def _instruction(candidate):
    return (f"Camera {candidate.camera}: place a target at floor "
            f"({candidate.floor[0]:.4f}, {candidate.floor[1]:.4f}); it should read near "
            f"image pixel ({candidate.pixel[0]:.4f}, {candidate.pixel[1]:.4f}) under chart "
            f"{candidate.chart_code}. Record the observed pixel and floor coordinates.")


def _present(claim, reading=None):
    candidate = claim["candidate"]
    return {
        "id": claim["id"], "defense": claim["defense"], "status": claim["status"],
        "claimed_by": claim["claimed_by"], "claimed_at": claim["claimed_at"],
        "session": claim["session"],
        "assignment": {**candidate, "instruction": _instruction(_as_candidate(candidate))},
        "other_location": claim["withheld"],
        "reading": reading,
    }


def _as_candidate(data):
    return Candidate(
        kind=data["kind"], seat=data["seat"], camera=data["camera"], board=data["board"],
        fit=data["fit"], chart_code=data["chart_code"], floor=tuple(data["floor"]),
        pixel=tuple(data["pixel"]), marker_gap=data["marker_gap"],
        frame_edge_distance=data["frame_edge_distance"], edge_reference=data["edge_reference"],
    )


def claim(conn, code, actor):
    room = room_book.scopes(conn, code)
    # The defense row serializes concurrent claimants: exactly one wins.
    conn.execute("SELECT code FROM defenses WHERE code=%s FOR UPDATE", (code,))
    existing = conn.execute("SELECT * FROM survey_claims WHERE defense=%s", (code,)).fetchone()
    if existing is not None:
        raise DomainError(409, f"Defense {code} already assigned to {existing['claimed_by']} "
                              f"(claim {existing['id']})")
    chosen, other = _evidence(conn, room, code)
    session = {
        "camera": chosen.camera, "board": chosen.board, "fit": chosen.fit,
        "chart_code": chosen.chart_code,
    }
    row = conn.execute(
        "INSERT INTO survey_claims(defense,camera,board,fit,chart_code,kind,seat,"
        "pixel_x,pixel_y,floor_x,floor_y,candidate,withheld,session,claimed_by) "
        "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
        (code, chosen.camera, chosen.board, chosen.fit, chosen.chart_code, chosen.kind,
         chosen.seat, chosen.pixel[0], chosen.pixel[1], chosen.floor[0], chosen.floor[1],
         Jsonb(chosen.as_json()), Jsonb(other), Jsonb(session), actor),
    ).fetchone()
    return _present(row)


def read_claim(conn, code):
    row = conn.execute(
        "SELECT c.*, r.id AS reading_id, r.board AS reading_board, "
        "r.chart_code AS reading_chart_code, r.pixel_x AS reading_pixel_x, "
        "r.pixel_y AS reading_pixel_y, r.floor_x AS reading_floor_x, "
        "r.floor_y AS reading_floor_y, r.residual, r.late, r.correction, "
        "r.submitted_chart_code, r.received_by, r.received_at "
        "FROM survey_claims c LEFT JOIN survey_readings r ON r.claim=c.id "
        "WHERE c.defense=%s", (code,),
    ).fetchone()
    if row is None:
        raise DomainError(404, "No survey landmark claimed for this defense")
    reading = None
    if row["reading_id"] is not None:
        reading = {
            "id": row["reading_id"],
            "board": row["reading_board"],
            "chart_code": row["reading_chart_code"],
            "pixel": [row["reading_pixel_x"], row["reading_pixel_y"]],
            "floor": [row["reading_floor_x"], row["reading_floor_y"]],
            "submitted_chart_code": row["submitted_chart_code"],
            "residual": row["residual"], "late": row["late"],
            "correction": row["correction"], "received_by": row["received_by"],
            "received_at": row["received_at"],
        }
    return _present(row, reading)


def submit(conn, claim_id, data, actor):
    row = conn.execute(
        "SELECT * FROM survey_claims WHERE id=%s FOR UPDATE", (claim_id,)
    ).fetchone()
    if row is None:
        raise DomainError(404, "Survey claim not found")
    if row["status"] == "measured":
        raise DomainError(409, "This survey landmark already has a reading")
    latest = conn.execute(
        "SELECT max(id) AS id FROM calibration_boards WHERE camera=%s", (row["camera"],)
    ).fetchone()["id"]
    original = np.asarray(conn.execute(
        "SELECT analysis FROM camera_fits WHERE id=%s", (row["fit"],)
    ).fetchone()["analysis"]["transform"], dtype=float)
    pixel = np.asarray(data.pixel, dtype=float)
    measured = np.asarray(data.floor, dtype=float)
    predicted = np.asarray(project(original, pixel))
    residual = float(np.linalg.norm(predicted - measured))
    superseded = row["board"] != latest
    correction = {
        "attributed_board": row["board"],
        "attributed_chart_code": row["chart_code"],
        "attributed_fit": row["fit"],
        "applied_to_fit": False,
        "late": superseded,
        "superseded_by_board": latest if superseded else None,
        "residual_against_original_fit": round(residual, 7),
        "within_original_tolerance": residual <= RANSAC_TOLERANCE,
        "submitted_chart_code": data.submitted_chart_code,
        "chart_code_matches_claim": (
            data.submitted_chart_code is None or data.submitted_chart_code == row["chart_code"]
        ),
    }
    if superseded:
        # A late reading stays with the chart it was taken against.  Show how
        # far the same pixel would move under the replacement chart, but do not
        # feed this reading into the new fit.
        state = current_camera_fit(conn, row["camera"])
        correction["superseded_by_chart_code"] = state["board"]["chart_code"] if state["board"] else None
        correction["delta_if_mapped_to_latest"] = (
            [round(float(v), 7) for v in (np.asarray(project(_transform(state["fit"]), pixel)) - predicted)]
            if state["fit"] is not None else None
        )
    reading = conn.execute(
        "INSERT INTO survey_readings(claim,board,chart_code,submitted_chart_code,"
        "pixel_x,pixel_y,floor_x,floor_y,residual,late,correction,received_by) "
        "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
        (row["id"], row["board"], row["chart_code"], data.submitted_chart_code,
         data.pixel[0], data.pixel[1], data.floor[0], data.floor[1], residual, superseded,
         Jsonb(correction), actor),
    ).fetchone()
    conn.execute("UPDATE survey_claims SET status='measured', measured_at=now() WHERE id=%s",
                 (row["id"],))
    return {**reading, "correction": correction}
