"""
Mouse AI - หนูหาชีสด้วยการเรียนรู้แบบลองผิดลองถูก (Q-Learning)
=================================================================
กติกาเกม:
- หนูได้กลิ่นชีสตลอดเวลา (รู้ตำแหน่ง/ระยะห่างไปชีสเสมอ) แต่ไม่รู้เส้นทางเดินจริง
- หนูต้องเดินสำรวจเขาวงกตด้วยการลองผิดลองถูก (trial and error)
- ทุกครั้งที่หนู "ตาย" (ในเกมจริงคือเดินช่องเดียวเกิน 3 นาที) หนูจะกลับไปเริ่มใหม่ที่ start
  -> ในการเทรน AI แทนที่ด้วยแนวคิด "episode": แต่ละรอบหนูเริ่มที่ start ใหม่เสมอ
     และถ้าเดินวนนานเกินไปโดยไม่เจอชีส (max_steps) ถือว่ารอบนั้นจบ แล้วเริ่มรอบใหม่

อัลกอริทึม: Q-Learning (Reinforcement Learning)
- หนูไม่รู้แผนที่ล่วงหน้า ต้องชนกำแพง/เดินวนไปมาเพื่อเรียนรู้เอง (trial and error)
- ใช้กลิ่น (ระยะห่างตรงไปยังชีสที่ลดลง/เพิ่มขึ้นในแต่ละก้าว) เป็นสัญญาณช่วยให้รางวัล
  (reward shaping) เพื่อให้เรียนรู้เร็วขึ้น เหมือนหนูจริงที่กลิ่นแรงขึ้นเมื่อเดินเข้าใกล้ชีส
"""

import json
import random
import math
from collections import defaultdict

DIRS = {
    "top":    (0, -1),
    "right":  (1, 0),
    "bottom": (0, 1),
    "left":   (-1, 0),
}
ACTIONS = list(DIRS.keys())


def load_maze(path="maze_data.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    grid_size = data["grid_size"]
    start = tuple(data["start"])
    exit_ = tuple(data["exit"])
    walls = {}
    for c in data["cells"]:
        walls[(c["x"], c["y"])] = c["walls"]
    return grid_size, start, exit_, walls


def smell_distance(pos, cheese):
    """ระยะห่างเส้นตรงจากหนูไปยังชีส (กลิ่น) - หนูรู้ค่านี้เสมอไม่ว่าจะอยู่ตรงไหน"""
    return math.dist(pos, cheese)


def valid_moves(pos, walls, grid_size):
    x, y = pos
    moves = []
    for direction, (dx, dy) in DIRS.items():
        if not walls[pos][direction]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid_size and 0 <= ny < grid_size:
                moves.append(direction)
    return moves


class MouseQLearning:
    def __init__(self, grid_size, start, cheese, walls,
                 alpha=0.2, gamma=0.9, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.999):
        self.grid_size = grid_size
        self.start = start
        self.cheese = cheese
        self.walls = walls
        self.alpha = alpha              # learning rate
        self.gamma = gamma              # discount factor
        self.epsilon = epsilon          # โอกาสเดินสุ่ม (explore) แทนใช้ความรู้เดิม (exploit)
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = defaultdict(lambda: {a: 0.0 for a in ACTIONS})

    def choose_action(self, pos, visited=None):
        moves = valid_moves(pos, self.walls, self.grid_size)
        # เลี่ยงช่องที่เพิ่งเดินไปแล้วในรอบนี้ก่อนเสมอ (ทั้งตอนสำรวจและตอนใช้ความรู้เดิม)
        # เพราะเขาวงกตนี้บางเส้นทางต้อง "เดินอ้อมออกห่างจากชีสก่อน" ถึงจะไปต่อได้
        # ถ้าไม่กันการเดินย้อนที่เดิม หนูจะติดวนซ้ำเพราะกลิ่นหลอกให้เดินกลับเข้าใกล้ตลอด
        candidates = moves
        if visited:
            fresh_moves = [a for a in moves if self.step(pos, a) not in visited]
            if fresh_moves:
                candidates = fresh_moves    # ยังมีทางใหม่ให้ลอง
            # ถ้าทางใหม่หมด (ตัน) ค่อยยอมให้เดินย้อนกลับเพื่อออกจากทางตัน

        if random.random() < self.epsilon:
            return random.choice(candidates)        # ลองผิดลองถูก: เดินสุ่มในทางที่ยังไม่ตัน
        q = self.q_table[pos]
        return max(candidates, key=lambda a: q[a])  # เลือกทางที่ Q-value สูงสุดในทางที่ยังไม่ตัน

    def step(self, pos, action):
        dx, dy = DIRS[action]
        return (pos[0] + dx, pos[1] + dy)

    def reward(self, old_pos, new_pos):
        if new_pos == self.cheese:
            return 100.0
        old_d = smell_distance(old_pos, self.cheese)
        new_d = smell_distance(new_pos, self.cheese)
        step_penalty = -1.0
        smell_bonus = (old_d - new_d) * 2.0         # เข้าใกล้ชีส = กลิ่นแรงขึ้น = รางวัล
        return step_penalty + smell_bonus

    def update_q(self, pos, action, reward, new_pos):
        moves_next = valid_moves(new_pos, self.walls, self.grid_size)
        best_next = max(self.q_table[new_pos][a] for a in moves_next) if moves_next else 0.0
        old_value = self.q_table[pos][action]
        self.q_table[pos][action] = old_value + self.alpha * (
            reward + self.gamma * best_next - old_value
        )

    def train(self, episodes=3000, max_steps_per_episode=3000, verbose=True):
        history = []
        for ep in range(1, episodes + 1):
            pos = self.start
            visited = {pos}
            steps = 0
            while pos != self.cheese and steps < max_steps_per_episode:
                action = self.choose_action(pos, visited)
                new_pos = self.step(pos, action)
                r = self.reward(pos, new_pos)
                self.update_q(pos, action, r, new_pos)
                pos = new_pos
                visited.add(pos)
                steps += 1
            history.append(steps)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if verbose and ep % 200 == 0:
                avg = sum(history[-200:]) / len(history[-200:])
                success = sum(1 for s in history[-200:] if s < max_steps_per_episode)
                print(f"Episode {ep:5d} | steps เฉลี่ย 200 รอบล่าสุด: {avg:7.1f} | สำเร็จ {success}/200 | epsilon: {self.epsilon:.3f}")

        return history

    def best_path(self, max_steps=5000):
        """หลังเทรนเสร็จ ให้หนูเดินตามความรู้ที่เรียนมา (ไม่มีการสุ่ม) เพื่อดูเส้นทางที่ดีที่สุด"""
        pos = self.start
        path = [pos]
        visited = {pos}
        for _ in range(max_steps):
            if pos == self.cheese:
                break
            moves = valid_moves(pos, self.walls, self.grid_size)
            fresh_moves = [a for a in moves if self.step(pos, a) not in visited]
            candidates = fresh_moves if fresh_moves else moves
            q = self.q_table[pos]
            action = max(candidates, key=lambda a: q[a])
            pos = self.step(pos, action)
            path.append(pos)
            visited.add(pos)
        return path


if __name__ == "__main__":
    grid_size, start, cheese, walls = load_maze("maze_data.json")
    print(f"เขาวงกตขนาด {grid_size}x{grid_size} | start={start} | ชีส (กลิ่นที่หนูตามหา)={cheese}")

    mouse = MouseQLearning(grid_size, start, cheese, walls)
    history = mouse.train(episodes=3000)

    path = mouse.best_path()
    if path[-1] == cheese:
        print(f"\nหนูเรียนรู้เส้นทางไปหาชีสสำเร็จ! ระยะทาง {len(path) - 1} ช่อง")
    else:
        print("\nหนูยังหาชีสไม่เจอในจำนวนก้าวที่กำหนด ลองเพิ่ม episodes หรือ max_steps")

    print("เส้นทางที่หนูเลือกเดิน (หลังเรียนรู้):")
    print(path)
