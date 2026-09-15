from typing import List

class Solution:
    def maximumSumOfHeights(self, heights: List[int]) -> int:
        n = len(heights)
        max_total = 0

        for i in range(n):
            # Calculate left part
            left = [0] * (i + 1)
            left[i] = heights[i]
            for j in range(i - 1, -1, -1):
                left[j] = min(heights[j], left[j + 1])
            left_sum = sum(left)

            # Calculate right part
            right_length = n - i
            right = [0] * right_length
            right[0] = heights[i]
            for j in range(i + 1, n):
                pos_in_right = j - i
                right[pos_in_right] = min(heights[j], right[pos_in_right - 1])
            right_sum = sum(right)

            # Update the maximum total
            current_total = left_sum + right_sum - heights[i]
            if current_total > max_total:
                max_total = current_total

        return max_total
