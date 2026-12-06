-- One supplemental survey landmark per defense, plus readings tied to the
-- chart that was in place when the landmark was claimed.
CREATE TABLE survey_claims (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    defense text NOT NULL UNIQUE REFERENCES defenses(code),
    camera text NOT NULL REFERENCES cameras(code),
    board bigint NOT NULL REFERENCES calibration_boards(id),
    fit bigint NOT NULL REFERENCES camera_fits(id),
    chart_code text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('protected_edge', 'speaker_marker')),
    seat text NOT NULL,
    pixel_x real NOT NULL CHECK (pixel_x >= 0 AND pixel_x <= 1),
    pixel_y real NOT NULL CHECK (pixel_y >= 0 AND pixel_y <= 1),
    floor_x real NOT NULL CHECK (floor_x >= 0 AND floor_x <= 1),
    floor_y real NOT NULL CHECK (floor_y >= 0 AND floor_y <= 1),
    candidate jsonb NOT NULL,
    withheld jsonb NOT NULL,
    session jsonb NOT NULL,
    claimed_by text NOT NULL,
    claimed_at timestamptz NOT NULL DEFAULT now(),
    status text NOT NULL DEFAULT 'claimed' CHECK (status IN ('claimed', 'measured')),
    measured_at timestamptz,
    FOREIGN KEY (defense, seat) REFERENCES seats(defense, code)
);

CREATE TABLE survey_readings (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    claim bigint NOT NULL UNIQUE REFERENCES survey_claims(id),
    board bigint NOT NULL REFERENCES calibration_boards(id),
    chart_code text NOT NULL,
    submitted_chart_code text,
    pixel_x real NOT NULL CHECK (pixel_x >= 0 AND pixel_x <= 1),
    pixel_y real NOT NULL CHECK (pixel_y >= 0 AND pixel_y <= 1),
    floor_x real NOT NULL CHECK (floor_x >= 0 AND floor_x <= 1),
    floor_y real NOT NULL CHECK (floor_y >= 0 AND floor_y <= 1),
    residual real,
    late boolean NOT NULL,
    correction jsonb NOT NULL,
    received_by text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX survey_readings_board ON survey_readings(board);
