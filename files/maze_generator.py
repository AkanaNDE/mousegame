"""
Maze Generator - เขาวงกตสำหรับเกมหนูหาชีส
=============================================
- ขนาดเขาวงกต: 30 x 30 ช่อง
- ขนาดช่องละ: 16 cm
- มีจุดเข้า (start) และจุดออก (exit/cheese) อย่างละ 1 จุด
- รับประกันว่ามีทางเดินเชื่อมจาก start ไปถึง exit เสมอ
  (เพราะใช้อัลกอริทึม Randomized DFS สร้าง spanning tree
   ซึ่งทำให้ทุกช่องในเขาวงกตเชื่อมถึงกันหมดโดยอัตโนมัติ)

โครงสร้างข้อมูล:
- แต่ละช่อง (cell) เก็บสถานะกำแพง 4 ด้าน: top, right, bottom, left
  True = มีกำแพง (เดินผ่านไม่ได้), False = ไม่มีกำแพง (เดินผ่านได้)
"""

import json
import random
from dataclasses import dataclass, field

# ---------------------------------------------------------
# ค่าคงที่ของเขาวงกต
# ---------------------------------------------------------
GRID_SIZE = 30          # จำนวนช่องต่อด้าน (30 x 30)
CELL_SIZE_CM = 16        # ขนาดช่องจริง (cm) - ใช้สำหรับ physics/scale ของเกม

DIRS = {
    "top":    (0, -1),
    "right":  (1, 0),
    "bottom": (0, 1),
    "left":   (-1, 0),
}
OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}


@dataclass
class Cell:
    x: int
    y: int
    walls: dict = field(default_factory=lambda: {"top": True, "right": True, "bottom": True, "left": True})
    visited: bool = False


class Maze:
    def __init__(self, size=GRID_SIZE, cell_size_cm=CELL_SIZE_CM, seed=None):
        self.size = size
        self.cell_size_cm = cell_size_cm
        if seed is not None:
            random.seed(seed)
        self.grid = [[Cell(x, y) for y in range(size)] for x in range(size)]
        self.start = (0, 0)
        self.exit = (size - 1, size - 1)

    def in_bounds(self, x, y):
        return 0 <= x < self.size and 0 <= y < self.size

    def neighbors_unvisited(self, cell):
        result = []
        for direction, (dx, dy) in DIRS.items():
            nx, ny = cell.x + dx, cell.y + dy
            if self.in_bounds(nx, ny) and not self.grid[nx][ny].visited:
                result.append((direction, self.grid[nx][ny]))
        return result

    def generate(self):
        """สร้างเขาวงกตด้วย Randomized Depth-First Search (Recursive Backtracker)
        วิธีนี้รับประกันว่าทุกช่องเชื่อมถึงกันเป็น spanning tree เดียว
        -> จุดเข้ากับจุดออกจะมีทางเดินถึงกันเสมอ (ไม่มีทางตันที่แยกขาด)
        """
        stack = []
        start_cell = self.grid[0][0]
        start_cell.visited = True
        stack.append(start_cell)

        while stack:
            current = stack[-1]
            unvisited = self.neighbors_unvisited(current)

            if not unvisited:
                stack.pop()
                continue

            direction, next_cell = random.choice(unvisited)
            # เปิดกำแพงระหว่าง current กับ next_cell ทั้งสองฝั่ง
            current.walls[direction] = False
            next_cell.walls[OPPOSITE[direction]] = False

            next_cell.visited = True
            stack.append(next_cell)

        self._set_entrance_exit_openings()

    def _set_entrance_exit_openings(self):
        """เปิดกำแพงด้านนอกตรงจุด start และ exit เพื่อระบุ 'ทางเข้า-ออก' จริง
        (จุด start อยู่มุมบนซ้าย เปิดกำแพงด้าน left,
         จุด exit อยู่มุมล่างขวา เปิดกำแพงด้าน right)"""
        sx, sy = self.start
        ex, ey = self.exit
        self.grid[sx][sy].walls["left"] = False
        self.grid[ex][ey].walls["right"] = False

    def to_dict(self):
        cells = []
        for x in range(self.size):
            for y in range(self.size):
                c = self.grid[x][y]
                cells.append({"x": c.x, "y": c.y, "walls": c.walls})
        return {
            "grid_size": self.size,
            "cell_size_cm": self.cell_size_cm,
            "start": self.start,
            "exit": self.exit,
            "cells": cells,
        }

    def save_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def bfs_path_exists(self):
        """ตรวจสอบ (verify) ว่ามีทางเดินจริงจาก start ไป exit หรือไม่"""
        from collections import deque
        visited = set()
        q = deque([self.start])
        visited.add(self.start)
        while q:
            x, y = q.popleft()
            if (x, y) == self.exit:
                return True
            cell = self.grid[x][y]
            for direction, (dx, dy) in DIRS.items():
                if not cell.walls[direction]:
                    nx, ny = x + dx, y + dy
                    if self.in_bounds(nx, ny) and (nx, ny) not in visited:
                        visited.add((nx, ny))
                        q.append((nx, ny))
        return False


if __name__ == "__main__":
    maze = Maze(size=GRID_SIZE, cell_size_cm=CELL_SIZE_CM, seed=42)
    maze.generate()

    print(f"เขาวงกตขนาด {GRID_SIZE}x{GRID_SIZE} (ช่องละ {CELL_SIZE_CM} cm)")
    print(f"จุดเริ่มต้น (start): {maze.start}")
    print(f"จุดออก/ชีส (exit): {maze.exit}")
    print(f"มีทางเดินเชื่อมถึงกันจริง: {maze.bfs_path_exists()}")

    maze.save_json("maze_data.json")
    print("บันทึกข้อมูลเขาวงกตที่ maze_data.json แล้ว")
