from typing import List
from collections import defaultdict

class Solution:
    def minCost(self, n: int, cost: List[List[int]]) -> int:
        prev_dp = {}
        
        # Initialize for the first pair (i=0)
        first_left = 0
        first_right = n - 1
        for L in [1, 2, 3]:
            for R in [1, 2, 3]:
                if L != R:
                    total = cost[0][L-1] + cost[first_right][R-1]
                    prev_dp[(L, R)] = total
        
        # Process the remaining pairs
        for i in range(1, n//2):
            current_right_pos = n - 1 - i
            curr_dp = defaultdict(lambda: float('inf'))
            for (prev_L, prev_R), prev_cost in prev_dp.items():
                for L in [1, 2, 3]:
                    if L == prev_L:
                        continue
                    for R in [1, 2, 3]:
                        if R == L or R == prev_R:
                            continue
                        # Compute the cost for this transition
                        new_cost = prev_cost + cost[i][L-1] + cost[current_right_pos][R-1]
                        key = (L, R)
                        if new_cost < curr_dp[key]:
                            curr_dp[key] = new_cost
            # Update prev_dp to current_dp, keeping only finite values
            prev_dp = {}
            for k, v in curr_dp.items():
                if v < float('inf'):
                    prev_dp[k] = v
            # Early exit if no possible states (though problem constraints should prevent this)
            if not prev_dp:
                return -1
        
        return min(prev_dp.values()) if prev_dp else 0
