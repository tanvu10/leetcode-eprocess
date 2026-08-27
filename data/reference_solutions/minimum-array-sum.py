from typing import List
from collections import defaultdict

class Solution:
    def minArraySum(self, nums: List[int], k: int, op1: int, op2: int) -> int:
        def get_options(x: int, k_val: int) -> List[tuple]:
            options = []
            # Option0: do nothing
            options.append((0, 0, x))
            # Option1: apply Op1
            v1 = (x + 1) // 2
            options.append((1, 0, v1))
            # Option2: apply Op2 if possible
            if x >= k_val:
                v2 = x - k_val
                options.append((0, 1, v2))
            # PathA: Op1 then Op2 (if possible)
            after_op1 = (x + 1) // 2
            if after_op1 >= k_val:
                valA = after_op1 - k_val
                options.append((1, 1, valA))
            # PathB: Op2 then Op1 (if possible)
            if x >= k_val:
                after_op2 = x - k_val
                valB = (after_op2 + 1) // 2
                options.append((1, 1, valB))
            return options
        
        current_dp = {(op1, op2): 0}
        
        for num in nums:
            next_dp = defaultdict(lambda: float('inf'))
            for (a, b), total in current_dp.items():
                for (c1, c2, val) in get_options(num, k):
                    new_a = a - c1
                    new_b = b - c2
                    if new_a >= 0 and new_b >= 0:
                        if total + val < next_dp[(new_a, new_b)]:
                            next_dp[(new_a, new_b)] = total + val
            current_dp = next_dp
        
        min_sum = float('inf')
        for key in current_dp:
            if current_dp[key] < min_sum:
                min_sum = current_dp[key]
        return min_sum
