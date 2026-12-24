# This is a distraction, but I'd like to write a headless version of minesweeper for fun.
# That's something I learned while doing leetcode, and trying to represent a chessboard in code for N Queens.
# Each tile can be in two states, revealed or unrevealed. revealed can have 10 values: mine neighbour count between 0 and 8, and mine.
# I think i don't need to worry toooooo much about performance because the bottleneck on this is the machine learning part, not the game part.
# To that end I think I will use numpy.

import random
import numpy as np



class Minesweeper:

    #For our boards, 9 means unrevealed.
    

    def __init__(self, board_dimensions=9, mine_count=10):
        self.n=board_dimensions
        self.mine_count=mine_count
        self.revealed = np.full((self.n,self.n), 9, dtype = np.uint8)
        self.underneath = None


    def _create_underneath(self, initial_guess):
        base = np.zeros((self.n, self.n), dtype = np.int8)

        mine_positions = random.sample([
                (a,b) 
                for a in range(self.n)
                for b in range(self.n)
                if (a,b) != initial_guess
            ],
            k = self.mine_count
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

        neighbours = np.stack([nw, n, ne, w, e, sw, s, se], axis=-1)
        underneath = neighbours.sum(axis=-1)
        underneath[base==1] = -1
        return underneath


    def _reveal(self, choice):
        if self.underneath[choice] == -1:
            print("GAME_OVER")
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
        return


    def turn(self, choice, show=False):
        if self.underneath is None:
            self.underneath = self._create_underneath(choice)

        self._reveal(choice)
        if show:
            print(self.revealed)

    def _get_neighbours(self, r, c):
        rows, cols = self.n, self.n
        return [
            (nr, nc)
            for nr in range(max(0,r-1), min(rows, r+2))
            for nc in range(max(0,c-1), min(cols, c+2))
            if (nr, nc) != (r,c)
        ]

if __name__ == "__main__":
    #Leaving this here so that I can test the game directly.

    game = Minesweeper()
    game.turn((random.choice(range(9)), random.choice(range(9))))

    # choice = (random.choice(range(n)), random.choice(range(n)))
    
    # if this is the first turn, generate the board such that the choice isn't a GAME_OVER
    # create mine positions
    mine_positions = set(random.sample([
            (a,b) 
            for a in range(n)
            for b in range(n)
            if (a,b) != choice
        ],
        k = mine_count
    ))   
    
    underneath = create_underneath(mine_positions, n)

    # update the field
    revealed = reveal(revealed,*choice)
    revealed = reveal(revealed,*(random.choice(range(9)), random.choice(range(9))))