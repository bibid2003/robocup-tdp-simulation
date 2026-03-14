"""
Shared constants for the RoboCup TDP simulation.

Single source of truth for all pitch geometry, robot parameters, kick
thresholds, match timing, and supervisor-assist settings.  Every module
in the project imports from here instead of hardcoding values.
"""

import math

# ── Pitch geometry ──────────────────────────────────────────────────
PITCH_X_HALF = 6.5        # half-length along X (metres)
PITCH_Z_HALF = 4.5        # half-width along Z (metres)
HALF_LENGTH_X = 7.0       # out-of-bounds threshold X
HALF_WIDTH_Z = 5.0        # out-of-bounds threshold Z
GOAL_X = 6.6              # goal-line x position
GOAL_Z_HALF = 1.0         # half-width of goal opening

# ── Robot placement defaults ────────────────────────────────────────
ROBOT_Y = 0.33            # NAO standing height (translation Y)
BALL_Y = 0.05             # ball resting height
GK_X = 4.7                # goalkeeper default X offset
FIELD_X = 2.0             # field-player default X offset

# ── Striker parameters ──────────────────────────────────────────────
STRIKER_KICK_DIST = 0.45  # max distance to attempt kick
STRIKER_KICK_ANGLE = 0.25 # max relative angle to attempt kick (rad)
STRIKER_KICK_FWD_MIN = 0.20   # kick-zone forward minimum
STRIKER_KICK_FWD_MAX = 0.42   # kick-zone forward maximum
STRIKER_KICK_LAT_MAX = 0.09   # kick-zone lateral maximum
STRIKER_KICK_REL_MAX = 0.22   # kick-zone relative angle maximum

# ── Defender parameters ─────────────────────────────────────────────
DEFENDER_INTERCEPT_ENTER = 1.5    # enter intercept radius
DEFENDER_INTERCEPT_KICK = 0.3     # kick trigger radius
DEFENDER_HOME_THRESHOLD = 0.2     # "at home" distance

# ── Goalkeeper parameters ───────────────────────────────────────────
GK_CLEAR_RANGE = 0.8      # rush-and-kick distance
GK_LATERAL_LIMIT = 0.9    # max lateral tracking offset
GK_RUSH_DIST = 2.0        # start side-tracking distance
GK_MAX_SIDE_STEPS = 8     # side-step count limit

# ── Navigation thresholds ───────────────────────────────────────────
TURN_THRESHOLD = 0.35     # rad – face target before walking
ARRIVE_THRESHOLD = 0.25   # m – close-enough to target

# ── Match timing ────────────────────────────────────────────────────
HALF_DURATION = 5 * 60.0  # seconds per half
BREAK_DURATION = 10.0     # half-time break (seconds)
KICKOFF_TIMER = 1.5       # freeze duration after reset (seconds)

# ── Supervisor-assisted kick ────────────────────────────────────────
KICK_COOLDOWN = 1.8       # seconds between kicks per robot
KICK_SPEED = 1.2          # soft assist speed (m/s)
KICK_SPEED_CAP = 1.6      # hard cap on ball horizontal speed
OWNER_RADIUS = 0.55       # ball-ownership trigger distance
OWNER_HOLD = 2.5          # seconds to hold ownership
KEEP_OUT = 1.4            # keep non-owners away radius
SWITCH_MARGIN = 0.25      # striker-switch hysteresis
MIN_HOLD = 1.5            # minimum hold time before striker switch

# ── Player base ─────────────────────────────────────────────────────
STANDUP_COOLDOWN = 4.0    # seconds between stand-up attempts
STANDUP_TILT_THRESHOLD = 0.85  # rad – roll/pitch beyond this = fallen
SONAR_OBSTACLE_DIST = 0.25     # sonar obstacle threshold (m)
PLAYER_KICK_COOLDOWN = 1.0     # per-robot kick cooldown (s)

# ── Data collection ─────────────────────────────────────────────────
EPISODE_START_DELAY = 0.5      # seconds to wait before starting new episode
