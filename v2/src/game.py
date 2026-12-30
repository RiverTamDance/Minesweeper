# This is a distraction, but I'd like to write a headless version of minesweeper for fun.
# That's something I learned while doing leetcode, and trying to represent a chessboard in code for N Queens.
# Each tile can be in two states, revealed or unrevealed. revealed can have 10 values: mine neighbour count between 0 and 8, and mine.
# I think i don't need to worry toooooo much about performance because the bottleneck on this is the machine learning part, not the game part.
# To that end I think I will use numpy.

import random
from dataclasses import dataclass
from enum import StrEnum, auto

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class GameConfig:
    row_count: int
    column_count: int
    mine_count: int
    seed: int | None = None

    @property
    def cells(self) -> int:
        return self.row_count * self.column_count

class GameState(StrEnum):
    PLAYING = auto()
    WON = auto()
    LOST = auto()

class Minesweeper:

    def __init__(self, underneath: npt.NDArray[np.int8], config: GameConfig) -> None:
        self.underneath = underneath
        self.config = config
        # For our board, 9 means unrevealed.
        self.revealed = np.full(
            (self.config.row_count, self.config.column_count), 
            9, 
            dtype = np.uint8
        )
        self.state = GameState.PLAYING

    @classmethod
    def from_first_choice(cls, choice, config):
        game = cls(cls._create_underneath(choice, config), config)
        game.turn(choice)
        return game
        
    @staticmethod
    def _create_underneath(initial_guess, config) -> npt.NDArray[np.int8]:
        base = np.zeros((config.row_count, config.column_count), dtype = np.int8)

        mine_positions = random.sample([
                (a,b) 
                for a in range(config.row_count)
                for b in range(config.column_count)
                if (a,b) != initial_guess
            ],
            k = config.mine_count
        )

        rows, cols = zip(*mine_positions)
        base[rows, cols] = 1

        padded = np.pad(base, 1, mode='constant', constant_values=0)
        
        nw = padded[:-2, :-2]
        n  = padded[:-2, 1:-1]
        ne = padded[:-2, 2:]
        w  = padded[1:-1, :-2]
        e  = padded[1:-1, 2:]
        sw = padded[2:, :-2]
        s  = padded[2:, 1:-1]
        se = padded[2:, 2:]

        underneath = (nw + n + ne + w + e + sw + s + se).astype(np.int8)
        underneath[base==1] = -1
        return underneath


    def _reveal(self, choice) -> None:
        if self.underneath[choice] == -1:
            self.state = GameState.LOST
            return
        if self.revealed[choice] != 9:
            return

        #reveal the tile clicked
        self.revealed[choice] = self.underneath[choice]
        stack = [choice]

        #reveal all connected 0 tiles and their neighbours.
        while stack:
            r, c = stack.pop()
            if self.underneath[(r,c)] == 0:
                neighbours = self._get_neighbours(r,c)
                for neighbour in neighbours:
                    if self.revealed[neighbour] == 9:
                        self.revealed[neighbour] = self.underneath[neighbour]
                        if self.revealed[neighbour] == 0:
                            stack.append(neighbour)
        
        if not np.count_nonzero(self.revealed == 9):
            game.state = GameState.WON


    def turn(self, choice, show=False) -> None:
        self._reveal(choice)
        if show:
            print(self.revealed)

    def _get_neighbours(self, r, c):
        rows, cols = self.config.row_count, self.config.column_count
        return [
            (nr, nc)
            for nr in range(max(0,r-1), min(rows, r+2))
            for nc in range(max(0,c-1), min(cols, c+2))
            if (nr, nc) != (r,c)
        ]

    def __str__(self):
        return str(self.revealed)

    @property
    def is_over(self) -> bool:
        return self.state is not GameState.PLAYING

if __name__ == "__main__":
    # Leaving this here so that I can test the game directly.
    
    config = GameConfig(
        row_count=9,
        column_count=9,
        mine_count=10,
        seed = 42,
    )
    choice = (random.choice(range(9)), random.choice(range(9)))
    game = Minesweeper.from_first_choice(choice, config)
    print(game)
    while not game.is_over:
        choice = (random.choice(range(9)), random.choice(range(9)))
        print(choice)
        game.turn(choice, show = True)