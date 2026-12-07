
start_space = [
    [0.0, 11.0], [1.0, 11.0], [2.0, 11.0], [-1.0, 11.0], [-2.0, 11.0],
    [3.0, 11.0], [4.0, 11.0], [-3.0, 11.0], [-4.0, 11.0]
]

GOAL_Y_RANGE = (-10.0, -9.0)

GOAL_THRESHOLD = 0.5
GOAL_Z_MIN = 1.0
GOAL_Z_MAX = 2.3

NUM_OBSTACLES = 13

# Cấu hình 3 cấp độ Curriculum Learning:
# - Level 1: Bản đồ trống trơn, chỉ có chấm đỏ đích ở cuối đường
# - Level 2: Bản đồ có các cột trụ nhẵn, không có gai
# - Level 3: Bản đồ đầy đủ cột trụ có gai xương rồng
MIN_CURRICULUM_LEVEL = 1
MAX_CURRICULUM_LEVEL = 3
CURRICULUM_LEVELS = {
    1: {"name": "Bản đồ trống (Chỉ có đích)", "num_obstacles": 0,            "has_spikes": False},
    2: {"name": "Cột trụ nhẵn (Không gai)",   "num_obstacles": NUM_OBSTACLES, "has_spikes": False},
    3: {"name": "Cột trụ gai xương rồng",     "num_obstacles": NUM_OBSTACLES, "has_spikes": True},
}

OBSTACLE_POSITIONS = [
    [-4.50, 7.50],
    [ 0.00, 7.00],
    [ 4.50, 7.50],
    [-2.50, 4.00],
    [ 2.50, 4.00],
    [ 0.00, 2.00],

    [-4.00, 0.50],
    [ 4.00, 0.50],
    [-2.20, -2.50],
    [ 2.20, -2.50],

    [-4.20, -5.00],
    [ 0.00, -5.50],

    [ 4.20, -5.00],
]

CYLINDER_RADIUS = 0.5
FIXED_OBSTACLE_HEIGHT = 3.0
MIN_OBSTACLE_HEIGHT = 3.0
MAX_OBSTACLE_HEIGHT = 3.0

RANDOMIZE_OBSTACLE_POSITIONS = True
OBSTACLE_X_RANGE = (-4.5, 4.5)
OBSTACLE_MIN_SPACING = 2.8
OBSTACLE_CLEARANCE_START_GOAL = 2.5


SPIKES_PER_PILLAR_MIN = 10
SPIKES_PER_PILLAR_MAX = 16

SPIKE_RADIUS_MIN = 0.05
SPIKE_RADIUS_MAX = 0.20
SPIKE_LENGTH_MIN = 0.30
SPIKE_LENGTH_MAX = 1.10

MAX_STEPS = 50
MAX_STAGNANT_STEPS = 15
STAGNANT_MIN_PROGRESS = 0.05
MAX_STEP_DISTANCE = 2.0
SUBSTEPS_PER_ACTION = 150

OVERMAP_PAST_GOAL_DISTANCE = 1.0
OVERMAP_BEHIND_START_DISTANCE = 1.0
OVERMAP_X_MARGIN = 1.5

MAP_LIMIT_X = 6.5
MAP_LIMIT_Y = 22.0
MIN_Z = 0.8
MAX_Z = 2.5

COLLISION_MARGIN = 0.05

IMG_WIDTH = 64
IMG_HEIGHT = 64
CAMERA_FOVY = 75.0
CAMERA_HALF_FOV = 37.5

MAX_ALPHA_DEG = 35.0
MAX_BETA_DEG = 30.0

OBS_STATE_REL_NOISE = 0.05
MAX_GOAL_DIST = 25.0

# Cấu hình 3D Vortex Bounded APF Teacher (chỉ chấm điểm qua Reward Shaping, không đưa vào obs)
APF_TEACHER_ENABLED = True
APF_BETA_SCALE = 0.005            # beta_eff = 0.005 * (100 - WR%) -> [0.0, 0.50]
APF_REWARD_SHARPNESS = 2.0        # r_apf = -beta_eff * (1 - exp(-2.0 * e^2))
APF_CYL_INFLUENCE_RANGE = 1.3     # Tầm ảnh hưởng từ vỏ cột trụ (m)
APF_CYL_RADIAL_GAIN = 1.2         # Trọng số lực đẩy hướng tâm cột
APF_CYL_VORTEX_GAIN = 0.8         # Trọng số lực xoáy tiếp tuyến phá local minima
APF_SPIKE_INFLUENCE_RANGE = 0.6   # Tầm ảnh hưởng từ đoạn thân & đầu gai (m)
APF_SPIKE_GAIN = 1.2              # Trọng số lực đẩy gai 3D
APF_SPIKE_Z_WEIGHT = 0.4          # Tỷ lệ lực đẩy trục Z cho gai
APF_Z_BOUND_MARGIN = 0.20         # Vùng đệm trần/sàn (m)
APF_Z_BOUND_GAIN = 0.6            # Trọng số đẩy tránh biên trần/sàn

GUI_CAMERA_TRACKING = True
GUI_CAMERA_DISTANCE = 3.5
GUI_CAMERA_ELEVATION = -20.0
GUI_CAMERA_AZIMUTH = -90.0
GUI_SHOW_RIGHT_UI = False
GUI_SHOW_LEFT_UI = False

GUI_SHOW_POV_WINDOW = True
GUI_POV_WINDOW_SIZE = 256
