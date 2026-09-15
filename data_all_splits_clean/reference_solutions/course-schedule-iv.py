from typing import List
from collections import deque

class Solution:
    def checkIfPrerequisite(self, numCourses: int, prerequisites: List[List[int]], queries: List[List[int]]) -> List[bool]:
        n = numCourses
        adj = [[] for _ in range(n)]
        for a, b in prerequisites:
            adj[a].append(b)
        
        # Initialize reachability matrix
        reach = [[False] * n for _ in range(n)]
        
        for u in range(n):
            visited = [False] * n
            visited[u] = True
            queue = deque([u])
            while queue:
                current = queue.popleft()
                for neighbor in adj[current]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            # Update the reachability for u
            for v in range(n):
                reach[u][v] = visited[v]
        
        # Process each query
        return [reach[u][v] for u, v in queries]
