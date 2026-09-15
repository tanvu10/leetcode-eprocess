from typing import List

class Solution:
    def containsNearbyAlmostDuplicate(self, nums: List[int], indexDiff: int, valueDiff: int) -> bool:
        if valueDiff < 0 or indexDiff < 0:
            return False
        width = valueDiff + 1
        buckets = {}
        for i, num in enumerate(nums):
            bucket_id = num // width
            # Check current bucket
            if bucket_id in buckets:
                prev_num, prev_i = buckets[bucket_id]
                if abs(num - prev_num) <= valueDiff and (i - prev_i) <= indexDiff:
                    return True
            # Check left bucket
            if (bucket_id - 1) in buckets:
                prev_num, prev_i = buckets[bucket_id - 1]
                if abs(num - prev_num) <= valueDiff and (i - prev_i) <= indexDiff:
                    return True
            # Check right bucket
            if (bucket_id + 1) in buckets:
                prev_num, prev_i = buckets[bucket_id + 1]
                if abs(num - prev_num) <= valueDiff and (i - prev_i) <= indexDiff:
                    return True
            # Update the current bucket with current number and index
            buckets[bucket_id] = (num, i)
            # Remove elements out of the window, but since we process in order, only keep the latest in each bucket
            # Older elements in the same bucket will be overwritten, and their indices are too old for future checks
        return False
