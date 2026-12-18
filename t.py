import pygame
import sys
import pandas as pd
import numpy as np
import math
from collections import defaultdict, deque
import heapq
import warnings

# Suppress sklearn warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Import AI model for stress prediction
try:
    from model import predict_stress_level as ai_predict_stress
    MODEL_LOADED = True
    print("✓ AI Model loaded successfully")
except (ImportError, FileNotFoundError) as e:
    MODEL_LOADED = False
    print(f"⚠ Warning: AI Model not loaded. Using fallback calculation.")
    print(f"  Error: {e}")

# ============================================================================
# CONFIGURATION - All adjustable parameters at the top
# ============================================================================
CONFIG = {
    'WIDTH': 1200,
    'HEIGHT': 700,
    'SIM_WIDTH': 900,
    'FPS': 60,
    'POINT_RADIUS': 8,
    'POINT_SPEED': 3,
    'INTERACTION_THRESHOLD': 50,
    'INTERACTION_COOLDOWN': 60,
    'GRID_SIZE': 80,
    'BG_COLOR': (245, 245, 250),
    'STREET_COLOR': (180, 180, 190),
    'PANEL_BG': (255, 255, 255),
    'PANEL_BORDER': (220, 220, 230),
    'PERSON_COLORS': [
        (231, 76, 60), (52, 152, 219), (46, 204, 113), (241, 196, 15),
        (155, 89, 182), (230, 126, 34), (26, 188, 156), (149, 165, 166)
    ],
    'TEXT_COLOR': (44, 62, 80),
    'BUTTON_PLUS': (46, 204, 113),
    'BUTTON_MINUS': (231, 76, 60),
    'BUTTON_HOVER': (52, 73, 94),
    'SELECTED_RING': (52, 152, 219),
    'AI_INDICATOR': (46, 204, 113),
    'FALLBACK_INDICATOR': (241, 196, 15),
    'FEATURE_MIN': 1,
    'FEATURE_MAX': 5,
    'CHART_HEIGHT': 150,
    'WARNING_THRESHOLD': 3.0,
    'WARNING_COLOR': (231, 76, 60),
    'WARNING_BLINK_SPEED': 30,
    'HISTORY_MAX_LENGTH': 300,
    'TAB_BUTTON_WIDTH': 180,
    'TAB_BUTTON_HEIGHT': 50,
    'TAB_ACTIVE_COLOR': (52, 152, 219),
    'TAB_INACTIVE_COLOR': (149, 165, 166),
}

# Feature questions (MUST match exactly with training data column names)
FEATURE_QUESTIONS = [
    'Kindly Rate your Sleep Quality',
    'How many times a week do you suffer headaches?',
    'How would you rate you academic performance?',
    'how would you rate your study load?',
    'How many times a week you practice extracurricular activities?'
]

# City locations
CITY_POINTS = {
    'Home': (100, 120),
    'School': (250, 350),
    'Park': (450, 180),
    'Cafe': (650, 240),
    'Office': (350, 520),
    'Shop': (550, 480),
    'Gym': (180, 580),
    'Library': (750, 420)
}

# Location effects - Features to be set to a single random integer (1-5) upon arrival
LOCATION_EFFECTS = {
    'Home': ['Sleep_Quality', 'Headaches'],
    'School': ['Academic_Perf', 'Study_Load'],
    'Park': ['Headaches', 'Extracurricular'],
    'Cafe': ['Headaches', 'Extracurricular'],
    'Office': ['Academic_Perf', 'Study_Load', 'Headaches'],
    'Shop': ['Extracurricular'],
    'Gym': ['Headaches', 'Extracurricular', 'Sleep_Quality'],
    'Library': ['Academic_Perf', 'Study_Load', 'Sleep_Quality']
}

# Feature names (internal representation)
FEATURE_NAMES = [
    'Sleep_Quality', 'Headaches', 'Academic_Perf', 'Study_Load', 'Extracurricular'
]

# Feature display names
FEATURE_DISPLAY = {
    'Sleep_Quality': 'Sleep',
    'Headaches': 'Headache',
    'Academic_Perf': 'Academic',
    'Study_Load': 'Study',
    'Extracurricular': 'Activity'
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def predict_stress_level(features_dict):
    """
    Predict stress level using AI model or fallback calculation.
    Input: Dict of 5 features {'Sleep_Quality': ..., 'Headaches': ..., ...}
    Output: Stress level (1-5)
    """
    features_list = [features_dict[name] for name in FEATURE_NAMES]
    
    if MODEL_LOADED:
        try:
            # Create DataFrame with exact column names from training
            feature_df = pd.DataFrame([features_list], columns=FEATURE_QUESTIONS)
            prediction = ai_predict_stress(feature_df)
            return clamp(round(prediction))
        except Exception as e:
            print(f"⚠ AI prediction failed: {e}. Using fallback.")
            return fallback_stress_calculation(features_list)
    else:
        return fallback_stress_calculation(features_list)


def fallback_stress_calculation(features_list):
    """
    Fallback stress calculation with weights aligned to feature importance.
    """
    sleep, headache, academic, study, activity = features_list
    
    # Weights based on feature importance (Study_Load: 0.226, Academic_Perf: 0.217, etc.)
    stress = (
        (6 - sleep) * 0.192 +  # Sleep_Quality: 0.192
        headache * 0.172 +     # Headaches: 0.172
        (6 - academic) * 0.217 + # Academic_Perf: 0.217
        study * 0.226 +        # Study_Load: 0.226
        (6 - activity) * 0.193 # Extracurricular: 0.193
    )
    
    return clamp(round(stress))


def clamp(value, min_val=None, max_val=None):
    """Clamp value between min and max"""
    if min_val is None:
        min_val = CONFIG['FEATURE_MIN']
    if max_val is None:
        max_val = CONFIG['FEATURE_MAX']
    return max(min_val, min(max_val, value))


def distance(pos1, pos2):
    """Calculate Euclidean distance"""
    return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)


def get_grid_neighbors(pos, grid_size):
    """Get valid grid neighbors for A* pathfinding"""
    x, y = pos
    neighbors = []
    for dx, dy in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
        nx, ny = x + dx * grid_size, y + dy * grid_size
        if 0 <= nx < CONFIG['SIM_WIDTH'] and 0 <= ny < CONFIG['HEIGHT']:
            neighbors.append((nx, ny))
    return neighbors


def a_star_pathfinding(start, goal, grid_size):
    """A* pathfinding algorithm for smooth navigation"""
    start_grid = (round(start[0] / grid_size) * grid_size, 
                  round(start[1] / grid_size) * grid_size)
    goal_grid = (round(goal[0] / grid_size) * grid_size,
                 round(goal[1] / grid_size) * grid_size)
    
    if start_grid == goal_grid:
        return [goal]
    
    open_set = []
    heapq.heappush(open_set, (0, start_grid))
    came_from = {}
    g_score = {start_grid: 0}
    f_score = {start_grid: distance(start_grid, goal_grid)}
    
    while open_set:
        current = heapq.heappop(open_set)[1]
        if current == goal_grid:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            smoothed = smooth_path(path)
            if smoothed[-1] != goal:
                smoothed.append(goal)
            return smoothed
        
        for neighbor in get_grid_neighbors(current, grid_size):
            tentative_g = g_score[current] + distance(current, neighbor)
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + distance(neighbor, goal_grid)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
    
    return [goal]


def smooth_path(path):
    """Smooth path by removing unnecessary waypoints"""
    if len(path) <= 2:
        return path
    smoothed = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if can_move_directly(path[i], path[j]):
                smoothed.append(path[j])
                i = j
                break
            j -= 1
        else:
            smoothed.append(path[i + 1])
            i += 1
    return smoothed


def can_move_directly(pos1, pos2):
    """Check if two points can be connected directly"""
    return True


# ============================================================================
# BUTTON CLASS
# ============================================================================

class Button:
    def __init__(self, rect, text, color, hover_color, action):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.color = color
        self.hover_color = hover_color
        self.action = action
        self.font = pygame.font.Font(None, 22)
        self.hovered = False
        self.click_cooldown = 0
    
    def update(self):
        if self.click_cooldown > 0:
            self.click_cooldown -= 1
    
    def draw(self, screen):
        color = self.hover_color if self.hovered else self.color
        pygame.draw.rect(screen, color, self.rect, border_radius=5)
        pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], self.rect, 2, border_radius=5)
        text_surf = self.font.render(self.text, True, (255, 255, 255))
        text_rect = text_surf.get_rect(center=self.rect.center)
        screen.blit(text_surf, text_rect)
    
    def check_hover(self, pos):
        self.hovered = self.rect.collidepoint(pos)
        return self.hovered
    
    def check_click(self, pos):
        if self.rect.collidepoint(pos) and self.click_cooldown == 0:
            self.action()
            self.click_cooldown = 10
            return True
        return False


# ============================================================================
# PERSON CLASS
# ============================================================================

class Person:
    def __init__(self, id, features, pos):
        self.id = id
        self.features = {k: clamp(v) for k, v in features.items()}
        self.stress_level = predict_stress_level(self.features)
        self.pos = list(pos)
        self.path = []
        self.path_index = 0
        self.target = None
        self.target_name = None
        self.selected = False
        self.color = CONFIG['PERSON_COLORS'][id % len(CONFIG['PERSON_COLORS'])]
        self.interaction_cooldown = 0
        self.last_interacted = set()
        self.velocity = [0, 0]
        self.waiting_time = 0
        self.reached_destination = False
        self.font = pygame.font.Font(None, 20)
        self.label_font = pygame.font.Font(None, 16)
        self.stress_history = deque(maxlen=CONFIG['HISTORY_MAX_LENGTH'])
        self.stress_history.append(self.stress_level)
    
    def set_target(self, target_name):
        """Set new destination and reset reached flag"""
        self.target_name = target_name
        self.target = CITY_POINTS[target_name]
        self.path = a_star_pathfinding(self.pos, self.target, CONFIG['GRID_SIZE'])
        self.path_index = 0
        self.waiting_time = 0
        self.reached_destination = False
    
    def update(self):
        """Update person state"""
        if self.interaction_cooldown > 0:
            self.interaction_cooldown -= 1
        
        if self.path and self.path_index < len(self.path):
            target_pos = self.path[self.path_index]
            dx = target_pos[0] - self.pos[0]
            dy = target_pos[1] - self.pos[1]
            dist = distance(self.pos, target_pos)
            
            if dist > CONFIG['POINT_SPEED']:
                self.pos[0] += (dx / dist) * CONFIG['POINT_SPEED']
                self.pos[1] += (dy / dist) * CONFIG['POINT_SPEED']
            else:
                self.pos = list(target_pos)
                self.path_index += 1
        
        if self.path and self.path_index >= len(self.path):
            if self.target_name in LOCATION_EFFECTS and not self.reached_destination:
                features = LOCATION_EFFECTS[self.target_name]
                for feat in features:
                    self.set_feature(feat, np.random.randint(1, 6), silent=True)
                self.reached_destination = True
            
            self.waiting_time += 1
            if self.waiting_time > np.random.randint(60, 180):
                self.choose_new_destination()
        
        if not self.path:
            self.choose_new_destination()
    
    def choose_new_destination(self):
        """Intelligently choose next destination based on stress level"""
        self.path = []
        self.path_index = 0
        self.waiting_time = 0
        self.reached_destination = False
        
        if self.stress_level >= 4:
            options = ['Park', 'Cafe', 'Home', 'Gym']
        elif self.stress_level <= 2:
            options = ['School', 'Library', 'Office']
        else:
            options = list(CITY_POINTS.keys())
        
        if self.target_name in options:
            options.remove(self.target_name)
        
        target_key = options[np.random.randint(0, len(options))]
        self.set_target(target_key)
    
    def update_stress(self):
        """Recalculate stress level using AI model"""
        old_stress = self.stress_level
        self.stress_level = predict_stress_level(self.features)
        if old_stress != self.stress_level:
            self.stress_history.append(self.stress_level)
    
    def set_feature(self, feat_name, value, silent=False):
        """Set feature to specific value"""
        if feat_name in self.features:
            old_val = self.features[feat_name]
            self.features[feat_name] = clamp(value)
            if old_val != self.features[feat_name]:
                self.update_stress()
    
    def adjust_feature(self, feat_name, delta, silent=False):
        """Adjust feature value"""
        if feat_name in self.features:
            old_val = self.features[feat_name]
            self.features[feat_name] = clamp(self.features[feat_name] + delta)
            if old_val != self.features[feat_name]:
                self.update_stress()
    
    def draw(self, screen):
        """Draw person on screen"""
        if self.selected:
            pygame.draw.circle(screen, CONFIG['SELECTED_RING'], 
                             (int(self.pos[0]), int(self.pos[1])), 
                             CONFIG['POINT_RADIUS'] + 5, 3)
        
        pygame.draw.circle(screen, self.color, 
                         (int(self.pos[0]), int(self.pos[1])), 
                         CONFIG['POINT_RADIUS'])
        
        pygame.draw.circle(screen, (255, 255, 255), 
                         (int(self.pos[0]), int(self.pos[1])), 
                         CONFIG['POINT_RADIUS'], 2)
        
        text = self.label_font.render(f"P{self.id+1}", True, CONFIG['TEXT_COLOR'])
        screen.blit(text, (self.pos[0] - 8, self.pos[1] - CONFIG['POINT_RADIUS'] - 18))
        
        stress_text = self.label_font.render(f"S:{self.stress_level}", True, CONFIG['TEXT_COLOR'])
        screen.blit(stress_text, (self.pos[0] - 12, self.pos[1] + CONFIG['POINT_RADIUS'] + 5))
    
    def interact(self, other):
        """Interact with another person - Set one feature to random 1-5"""
        if self.interaction_cooldown > 0 or other.id in self.last_interacted:
            return
        
        feat = np.random.choice(FEATURE_NAMES)
        new_value = np.random.randint(1, 6)
        self.set_feature(feat, new_value, silent=True)
        other.set_feature(feat, new_value, silent=True)
        
        self.interaction_cooldown = CONFIG['INTERACTION_COOLDOWN']
        other.interaction_cooldown = CONFIG['INTERACTION_COOLDOWN']
        self.last_interacted.add(other.id)
        other.last_interacted.add(self.id)


def create_buttons_for_person(person):
    global panel_buttons
    panel_buttons = []
    sim_btn_ys = [185 + i * 70 for i in range(5)]
    button_x_plus = CONFIG['SIM_WIDTH'] + 70
    button_x_minus = CONFIG['SIM_WIDTH'] + 115
    for i, feat in enumerate(FEATURE_NAMES):
        btn_y = sim_btn_ys[i]
        plus_btn = Button(
            (button_x_plus, btn_y, 35, 35),
            "+",
            CONFIG['BUTTON_PLUS'],
            CONFIG['BUTTON_HOVER'],
            lambda f=feat: person.adjust_feature(f, 1)
        )
        minus_btn = Button(
            (button_x_minus, btn_y, 35, 35),
            "-",
            CONFIG['BUTTON_MINUS'],
            CONFIG['BUTTON_HOVER'],
            lambda f=feat: person.adjust_feature(f, -1)
        )
        panel_buttons.extend([plus_btn, minus_btn])


# ============================================================================
# DRAWING FUNCTIONS
# ============================================================================

def draw_warning_light(screen, is_warning, blink_counter):
    """Draw warning light indicator"""
    light_x = CONFIG['WIDTH'] - 80
    light_y = 20
    light_radius = 15
    
    if is_warning:
        blink_on = (blink_counter // CONFIG['WARNING_BLINK_SPEED']) % 2 == 0
        if blink_on:
            pygame.draw.circle(screen, CONFIG['WARNING_COLOR'], (light_x, light_y), light_radius)
            pygame.draw.circle(screen, (255, 255, 255), (light_x, light_y), light_radius, 3)
        else:
            pygame.draw.circle(screen, (100, 100, 100), (light_x, light_y), light_radius)
            pygame.draw.circle(screen, (150, 150, 150), (light_x, light_y), light_radius, 3)
    else:
        pygame.draw.circle(screen, (100, 100, 100), (light_x, light_y), light_radius)
        pygame.draw.circle(screen, (150, 150, 150), (light_x, light_y), light_radius, 3)
    
    font = pygame.font.Font(None, 16)
    label = font.render("ALERT", True, CONFIG['TEXT_COLOR'])
    screen.blit(label, (light_x - 20, light_y + 20))


def draw_line_chart(screen, persons, chart_x, chart_y, chart_width, chart_height):
    """Draw line chart for stress history"""
    pygame.draw.rect(screen, (255, 255, 255), (chart_x, chart_y, chart_width, chart_height))
    pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], (chart_x, chart_y, chart_width, chart_height), 2)
    
    font = pygame.font.Font(None, 18)
    title = font.render("Stress Level History", True, CONFIG['TEXT_COLOR'])
    screen.blit(title, (chart_x + 10, chart_y - 25))
    
    for level in range(1, 6):
        y = chart_y + chart_height - (level * chart_height / 5)
        pygame.draw.line(screen, (230, 230, 230), (chart_x, y), (chart_x + chart_width, y), 1)
        label = font.render(str(level), True, CONFIG['TEXT_COLOR'])
        screen.blit(label, (chart_x - 20, y - 8))
    
    max_history = max(len(p.stress_history) for p in persons)
    if max_history > 1:
        for person in persons:
            if len(person.stress_history) < 2:
                continue
            
            history_list = list(person.stress_history)
            for i in range(len(history_list) - 1):
                x1 = chart_x + (i / max_history) * chart_width
                x2 = chart_x + ((i + 1) / max_history) * chart_width
                y1 = chart_y + chart_height - (history_list[i] / 5) * chart_height
                y2 = chart_y + chart_height - (history_list[i + 1] / 5) * chart_height
                pygame.draw.line(screen, person.color, (x1, y1), (x2, y2), 2)


def draw_bar_chart(screen, persons, chart_x, chart_y, chart_width, chart_height):
    """Draw bar chart for current stress levels"""
    pygame.draw.rect(screen, (255, 255, 255), (chart_x, chart_y, chart_width, chart_height))
    pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], (chart_x, chart_y, chart_width, chart_height), 2)
    
    font = pygame.font.Font(None, 18)
    title = font.render("Current Stress Levels", True, CONFIG['TEXT_COLOR'])
    screen.blit(title, (chart_x + 10, chart_y - 25))
    
    bar_width = chart_width / len(persons) - 10
    for i, person in enumerate(persons):
        bar_x = chart_x + i * (chart_width / len(persons)) + 5
        bar_height_val = (person.stress_level / 5) * (chart_height - 30)
        bar_y = chart_y + chart_height - bar_height_val - 20
        
        pygame.draw.rect(screen, person.color, (bar_x, bar_y, bar_width, bar_height_val), border_radius=3)
        pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], (bar_x, bar_y, bar_width, bar_height_val), 2, border_radius=3)
        
        label = font.render(f"P{person.id + 1}", True, CONFIG['TEXT_COLOR'])
        screen.blit(label, (bar_x + bar_width / 2 - 12, chart_y + chart_height - 15))
        
        stress_label = font.render(str(person.stress_level), True, CONFIG['TEXT_COLOR'])
        screen.blit(stress_label, (bar_x + bar_width / 2 - 5, bar_y - 20))


def draw_statistics(screen, persons, stats_x, stats_y):
    """Draw statistics panel"""
    font = pygame.font.Font(None, 20)
    
    stress_levels = [p.stress_level for p in persons]
    avg_stress = sum(stress_levels) / len(stress_levels)
    max_stress = max(stress_levels)
    min_stress = min(stress_levels)
    
    pygame.draw.rect(screen, (255, 255, 255), (stats_x, stats_y, 350, 120), border_radius=5)
    pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], (stats_x, stats_y, 350, 120), 2, border_radius=5)
    
    title_font = pygame.font.Font(None, 22)
    title = title_font.render("Statistics", True, CONFIG['TEXT_COLOR'])
    screen.blit(title, (stats_x + 10, stats_y + 10))
    
    avg_color = CONFIG['WARNING_COLOR'] if avg_stress > CONFIG['WARNING_THRESHOLD'] else CONFIG['BUTTON_PLUS']
    avg_text = font.render(f"Average Stress: {avg_stress:.2f}", True, avg_color)
    screen.blit(avg_text, (stats_x + 10, stats_y + 40))
    
    max_text = font.render(f"Maximum Stress: {max_stress}", True, CONFIG['TEXT_COLOR'])
    screen.blit(max_text, (stats_x + 10, stats_y + 65))
    
    min_text = font.render(f"Minimum Stress: {min_stress}", True, CONFIG['TEXT_COLOR'])
    screen.blit(min_text, (stats_x + 10, stats_y + 90))


def draw_legend(screen, persons, legend_x, legend_y):
    """Draw legend for person colors"""
    font = pygame.font.Font(None, 18)
    
    pygame.draw.rect(screen, (255, 255, 255), (legend_x, legend_y, 350, 120), border_radius=5)
    pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], (legend_x, legend_y, 350, 120), 2, border_radius=5)
    
    title = font.render("Legend", True, CONFIG['TEXT_COLOR'])
    screen.blit(title, (legend_x + 10, legend_y + 10))
    
    for i, person in enumerate(persons):
        row = i // 4
        col = i % 4
        x = legend_x + 10 + col * 85
        y = legend_y + 40 + row * 30
        
        pygame.draw.circle(screen, person.color, (x + 8, y + 8), 6)
        label = font.render(f"P{person.id + 1}", True, CONFIG['TEXT_COLOR'])
        screen.blit(label, (x + 20, y + 2))


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    pygame.init()
    screen = pygame.display.set_mode((CONFIG['WIDTH'], CONFIG['HEIGHT']))
    pygame.display.set_caption("City Stress Simulation - AI Enhanced with Charts")
    clock = pygame.time.Clock()
    
    positions = [
        [100, 120], [250, 350], [450, 180], [650, 240],
        [350, 520], [550, 480], [180, 580], [750, 420]
    ]
    
    features_data = [{name: 3 for name in FEATURE_NAMES} for _ in range(8)]
    current_person = 0
    previous_current = -1
    setup_buttons = []
    setup_done = False
    persons = None
    selected_person = None
    panel_buttons = []
    
    current_tab = 'simulation'
    tab_buttons = []
    blink_counter = 0
    
    title_font = pygame.font.Font(None, 28)
    label_font = pygame.font.Font(None, 20)
    small_font = pygame.font.Font(None, 16)
    tiny_font = pygame.font.Font(None, 14)
    
    def create_tab_buttons():
        nonlocal tab_buttons
        tab_buttons = []
        sim_btn = Button(
            (10, 10, CONFIG['TAB_BUTTON_WIDTH'], CONFIG['TAB_BUTTON_HEIGHT']),
            "Live Simulation",
            CONFIG['TAB_ACTIVE_COLOR'] if current_tab == 'simulation' else CONFIG['TAB_INACTIVE_COLOR'],
            CONFIG['BUTTON_HOVER'],
            lambda: switch_tab('simulation')
        )
        chart_btn = Button(
            (200, 10, CONFIG['TAB_BUTTON_WIDTH'], CONFIG['TAB_BUTTON_HEIGHT']),
            "Statistics & Charts",
            CONFIG['TAB_ACTIVE_COLOR'] if current_tab == 'charts' else CONFIG['TAB_INACTIVE_COLOR'],
            CONFIG['BUTTON_HOVER'],
            lambda: switch_tab('charts')
        )
        tab_buttons = [sim_btn, chart_btn]
    
    def switch_tab(tab):
        nonlocal current_tab
        current_tab = tab
        create_tab_buttons()  # Recreate buttons to update their colors
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = pygame.mouse.get_pos()
                
                if not setup_done:
                    for button in setup_buttons:
                        button.check_click(mouse_pos)
                else:
                    for button in tab_buttons:
                        button.check_click(mouse_pos)
                    
                    if current_tab == 'simulation':
                        if mouse_pos[0] < CONFIG['SIM_WIDTH']:
                            clicked_person = False
                            for i, person in enumerate(persons):
                                if distance(person.pos, mouse_pos) < CONFIG['POINT_RADIUS'] + 10:
                                    for p in persons:
                                        p.selected = False
                                    person.selected = True
                                    selected_person = i
                                    create_buttons_for_person(person)
                                    clicked_person = True
                                    break
                            if not clicked_person:
                                for p in persons:
                                    p.selected = False
                                selected_person = None
                                panel_buttons = []
                        else:
                            for button in panel_buttons:
                                button.check_click(mouse_pos)
            
            elif event.type == pygame.MOUSEMOTION:
                mouse_pos = pygame.mouse.get_pos()
                if not setup_done:
                    for button in setup_buttons:
                        button.check_hover(mouse_pos)
                else:
                    for button in tab_buttons:
                        button.check_hover(mouse_pos)
                    if current_tab == 'simulation':
                        for button in panel_buttons:
                            button.check_hover(mouse_pos)
        
        if not setup_done:
            if current_person != previous_current:
                setup_buttons = []
                setup_btn_ys = [100 + i * 70 for i in range(5)]
                plus_x = 450
                minus_x = 500
                for i, feat in enumerate(FEATURE_NAMES):
                    btn_y = setup_btn_ys[i]
                    def plus_act(f=feat):
                        features_data[current_person][f] = clamp(features_data[current_person][f] + 1)
                    plus_btn = Button((plus_x, btn_y, 35, 35), "+", CONFIG['BUTTON_PLUS'], CONFIG['BUTTON_HOVER'], plus_act)
                    def minus_act(f=feat):
                        features_data[current_person][f] = clamp(features_data[current_person][f] - 1)
                    minus_btn = Button((minus_x, btn_y, 35, 35), "-", CONFIG['BUTTON_MINUS'], CONFIG['BUTTON_HOVER'], minus_act)
                    setup_buttons.extend([plus_btn, minus_btn])
                
                nav_y = 420
                if current_person > 0:
                    def prev_act():
                        nonlocal current_person
                        current_person -= 1
                    prev_btn = Button((50, nav_y, 60, 35), "Previous", (150, 150, 150), CONFIG['BUTTON_HOVER'], prev_act)
                    setup_buttons.append(prev_btn)
                
                def next_act():
                    nonlocal current_person, setup_done
                    if current_person < 7:
                        current_person += 1
                    else:
                        setup_done = True
                next_text = "Next" if current_person < 7 else "Start Simulation"
                next_btn = Button((130, nav_y, 120, 35), next_text, CONFIG['BUTTON_PLUS'], CONFIG['BUTTON_HOVER'], next_act)
                setup_buttons.append(next_btn)
                
                previous_current = current_person
        else:
            if persons is None:
                persons = [Person(i, features_data[i], positions[i]) for i in range(8)]
                selected_person = None
                panel_buttons = []
                create_tab_buttons()  # Initialize tab buttons after setup
            
            for person in persons:
                person.update()
            
            for button in panel_buttons:
                button.update()
            
            for button in tab_buttons:
                button.update()  # Update tab buttons to manage cooldown
            
            for i in range(len(persons)):
                for j in range(i + 1, len(persons)):
                    if distance(persons[i].pos, persons[j].pos) < CONFIG['INTERACTION_THRESHOLD']:
                        persons[i].interact(persons[j])
            
            blink_counter += 1
        
        if not setup_done:
            screen.fill(CONFIG['PANEL_BG'])
            title = title_font.render(f"Setup Initial Values for Person {current_person + 1}/8", True, CONFIG['TEXT_COLOR'])
            screen.blit(title, (50, 20))
            y_offset = 60
            for i, (q, feat) in enumerate(zip(FEATURE_QUESTIONS, FEATURE_NAMES)):
                q_surf = small_font.render(q, True, CONFIG['TEXT_COLOR'])
                screen.blit(q_surf, (50, y_offset))
                y_offset += 30
                val = features_data[current_person][feat]
                val_surf = title_font.render(str(val), True, CONFIG['TEXT_COLOR'])
                screen.blit(val_surf, (400, y_offset))
                y_offset += 40
            for button in setup_buttons:
                button.draw(screen)
        else:
            screen.fill(CONFIG['BG_COLOR'])
            
            for button in tab_buttons:
                button.draw(screen)
            
            stress_levels = [p.stress_level for p in persons]
            avg_stress = sum(stress_levels) / len(stress_levels)
            is_warning = avg_stress > CONFIG['WARNING_THRESHOLD']
            draw_warning_light(screen, is_warning, blink_counter)
            
            if current_tab == 'simulation':
                y_start = 80
                
                for x in range(0, CONFIG['SIM_WIDTH'], CONFIG['GRID_SIZE']):
                    pygame.draw.line(screen, CONFIG['STREET_COLOR'], (x, y_start), (x, CONFIG['HEIGHT']), 1)
                for y in range(y_start, CONFIG['HEIGHT'], CONFIG['GRID_SIZE']):
                    pygame.draw.line(screen, CONFIG['STREET_COLOR'], (0, y), (CONFIG['SIM_WIDTH'], y), 1)
                
                for name, pos in CITY_POINTS.items():
                    pygame.draw.circle(screen, (100, 100, 100), pos, 6)
                    pygame.draw.circle(screen, (200, 200, 200), pos, 6, 2)
                    text = small_font.render(name, True, CONFIG['TEXT_COLOR'])
                    screen.blit(text, (pos[0] + 10, pos[1] - 8))
                
                for person in persons:
                    person.draw(screen)
                
                status_color = CONFIG['AI_INDICATOR'] if MODEL_LOADED else CONFIG['FALLBACK_INDICATOR']
                status_text = "AI Model: Active" if MODEL_LOADED else "AI Model: Fallback"
                pygame.draw.circle(screen, status_color, (15, y_start + 5), 6)
                status_label = tiny_font.render(status_text, True, CONFIG['TEXT_COLOR'])
                screen.blit(status_label, (25, y_start))
                
                panel_x = CONFIG['SIM_WIDTH']
                panel_width = CONFIG['WIDTH'] - CONFIG['SIM_WIDTH']
                pygame.draw.rect(screen, CONFIG['PANEL_BG'], (panel_x, y_start, panel_width, CONFIG['HEIGHT'] - y_start))
                pygame.draw.line(screen, CONFIG['PANEL_BORDER'], (panel_x, y_start), (panel_x, CONFIG['HEIGHT']), 2)
                
                if selected_person is not None:
                    person = persons[selected_person]
                    y_offset = y_start + 20
                    title = title_font.render(f"Person {person.id + 1}", True, CONFIG['TEXT_COLOR'])
                    screen.blit(title, (panel_x + 20, y_offset))
                    y_offset += 40
                    
                    stress_color = [
                        (46, 204, 113), (52, 152, 219), (241, 196, 15),
                        (230, 126, 34), (231, 76, 60)
                    ][person.stress_level - 1]
                    
                    pygame.draw.rect(screen, stress_color, 
                                   (panel_x + 20, y_offset, panel_width - 40, 30), 
                                   border_radius=5)
                    stress_text = label_font.render(f"Stress Level: {person.stress_level}", 
                                                  True, (255, 255, 255))
                    screen.blit(stress_text, (panel_x + 30, y_offset + 7))
                    y_offset += 50
                    
                    ai_label = tiny_font.render(
                        "★ AI Predicted" if MODEL_LOADED else "⚠ Fallback Calc",
                        True, status_color
                    )
                    screen.blit(ai_label, (panel_x + 20, y_offset))
                    y_offset += 25
                    
                    if person.target_name:
                        dest_text = small_font.render(f"Going to: {person.target_name}", 
                                                    True, CONFIG['TEXT_COLOR'])
                        screen.blit(dest_text, (panel_x + 20, y_offset))
                    y_offset += 30
                    
                    y_offset = y_start + 165
                    for i, feat in enumerate(FEATURE_NAMES):
                        y_pos = y_offset + i * 70
                        display_name = FEATURE_DISPLAY[feat]
                        feat_text = label_font.render(f"{display_name}:", True, CONFIG['TEXT_COLOR'])
                        screen.blit(feat_text, (panel_x + 20, y_pos))
                        value_text = title_font.render(str(person.features[feat]), True, CONFIG['TEXT_COLOR'])
                        screen.blit(value_text, (panel_x + 20, y_pos + 25))
                        bar_x = panel_x + 160
                        bar_y = y_pos + 30
                        bar_width = panel_width - 180
                        pygame.draw.rect(screen, CONFIG['PANEL_BORDER'], 
                                       (bar_x, bar_y, bar_width, 15), border_radius=3)
                        fill_width = (person.features[feat] / CONFIG['FEATURE_MAX']) * bar_width
                        pygame.draw.rect(screen, stress_color, 
                                       (bar_x, bar_y, fill_width, 15), border_radius=3)
                    
                    for button in panel_buttons:
                        button.draw(screen)
                else:
                    y_offset = y_start + 50
                    inst_title = title_font.render("Instructions", True, CONFIG['TEXT_COLOR'])
                    screen.blit(inst_title, (panel_x + 20, y_offset))
                    y_offset += 40
                    instructions = [
                        "Click on any person",
                        "to view and adjust",
                        "their features.",
                        "",
                        "Stress is predicted",
                        "using AI model" if MODEL_LOADED else "using fallback calc",
                        "(see top-left icon).",
                        "",
                        "People move between",
                        "city locations based",
                        "on their stress levels.",
                        "",
                        "High stress → Park/Cafe",
                        "Low stress → School/Office",
                    ]
                    for inst in instructions:
                        text = small_font.render(inst, True, CONFIG['TEXT_COLOR'])
                        screen.blit(text, (panel_x + 20, y_offset))
                        y_offset += 22
            
            else:
                y_start = 80
                
                draw_statistics(screen, persons, 50, y_start)
                draw_legend(screen, persons, 450, y_start)
                
                chart1_y = y_start + 140
                draw_line_chart(screen, persons, 50, chart1_y, 750, 200)
                
                chart2_y = chart1_y + 240
                draw_bar_chart(screen, persons, 50, chart2_y, 750, 200)
        
        pygame.display.flip()
        clock.tick(CONFIG['FPS'])
    
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()