import itertools
from typing import List

class Solution:
    def findMinimumTime(self, strength: List[int], k: int) -> int:
        min_time = float('inf')
        for perm in itertools.permutations(strength):
            current_time = 0
            x = 1
            for s in perm:
                # Calculate the minimal time t where x * t >= s
                t = (s + x - 1) // x  # Equivalent to ceiling division
                current_time += t
                x += k
            if current_time < min_time:
                min_time = current_time
        return min_time
