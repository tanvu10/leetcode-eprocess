import bisect

class Solution:
    def maxDepthBST(self, order: List[int]) -> int:
        if not order:
            return 0
        
        sorted_list = []
        depth = {}
        max_depth = 0
        
        for x in order:
            idx = bisect.bisect_left(sorted_list, x)
            predecessor = sorted_list[idx-1] if idx > 0 else None
            successor = sorted_list[idx] if idx < len(sorted_list) else None
            
            current_depth = 1
            if predecessor is not None:
                current_depth = max(current_depth, depth[predecessor] + 1)
            if successor is not None:
                current_depth = max(current_depth, depth[successor] + 1)
            
            depth[x] = current_depth
            if current_depth > max_depth:
                max_depth = current_depth
            
            bisect.insort(sorted_list, x)
        
        return max_depth
