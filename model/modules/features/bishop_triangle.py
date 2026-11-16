from .int8_rows import Int8Rows


class BishopTriangle(Int8Rows):
    HASH = 0x42545231
    FEATURE_NAME = "Bishop_Triangle"
    INPUT_FEATURE_NAME = "Bishop_Triangle"
    MAX_ACTIVE_FEATURES = 10

    NUM_INPUTS = 2 * 64 * 16
    NUM_REAL_FEATURES = NUM_INPUTS
