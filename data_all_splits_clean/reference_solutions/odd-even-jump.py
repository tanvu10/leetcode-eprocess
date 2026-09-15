import bisect
from typing import List

class Solution:
    def oddEvenJumps(self, arr: List[int]) -> int:
        n = len(arr)
        higher = [-1] * n
        lower = [-1] * n
        
        sorted_list = []  # Sorted by (value, index)
        
        for i in range(n-1, -1, -1):
            current_val = arr[i]
            current_idx = i
            
            # Compute higher[i]
            # Find the first element with value >= current_val
            pos_high = bisect.bisect_left(sorted_list, (current_val, -float('inf')))
            if pos_high < len(sorted_list):
                higher[i] = sorted_list[pos_high][1]
            else:
                higher[i] = -1
                
            # Compute lower[i]
            # Find the largest value <= current_val
            pos_low = bisect.bisect_right(sorted_list, (current_val, float('inf'))) - 1
            if pos_low >= 0:
                v_max = sorted_list[pos_low][0]
                # Find the first occurrence of v_max to get the smallest index
                left_pos = bisect.bisect_left(sorted_list, (v_max, -float('inf')))
                lower[i] = sorted_list[left_pos][1]
            else:
                lower[i] = -1
                
            # Insert current element into the sorted list
            insert_pos = bisect.bisect_left(sorted_list, (current_val, current_idx))
            sorted_list.insert(insert_pos, (current_val, current_idx))
        
        # Dynamic Programming to determine good starting indices
        dp_odd = [False] * n
        dp_even = [False] * n
        dp_odd[-1] = True
        dp_even[-1] = True
        
        for i in range(n-2, -1, -1):
            # Compute dp_odd[i]: next jump is odd, so look at higher[i]
            if higher[i] != -1:
                dp_odd[i] = dp_even[higher[i]]
            else:
                dp_odd[i] = False
            # Compute dp_even[i]: next jump is even, so look at lower[i]
            if lower[i] != -1:
                dp_even[i] = dp_odd[lower[i]]
            else:
                dp_even[i] = False
        
        return sum(dp_odd)
