"""A bounded streaming implementation of the exact frozen inventory."""
from collections import defaultdict, deque

from distant_bank import DEPTH, HISTORY, LOCAL, LONG, MIN_AGE


class OnlineBank:
    def __init__(self):
        self.position=0
        self.context=deque(maxlen=DEPTH)
        self.age=deque()
        self.index=defaultdict(deque)

    def observe(self, token):
        """Commit the supplied token only after prediction for its position."""
        at=self.position
        suffix=tuple(self.context)
        keys=tuple(suffix[-d:] for d in range(1,len(suffix)+1))
        self.age.append((at,keys))
        for key in keys:
            self.index[key].append((at,token))
        self.context.append(token)
        self.position+=1
        self.evict()

    def evict(self):
        floor=self.position-HISTORY
        while self.age and self.age[0][0]<floor:
            at,keys=self.age.popleft()
            for key in keys:
                values=self.index[key]
                assert values[0][0]==at
                values.popleft()
                if not values:
                    del self.index[key]

    def query(self, region, width):
        at=self.position
        suffix=tuple(self.context)
        found={}
        for depth in range(len(suffix),0,-1):
            minimum=max(depth,at-HISTORY)
            maximum=at-MIN_AGE
            if region=="local":
                minimum=max(depth,at-LOCAL+depth)
            elif region=="far":
                maximum=at-LOCAL-1
            elif region=="outside512":
                maximum=at-LONG-1
            for position,value in reversed(self.index.get(suffix[-depth:],())):
                if position>maximum:
                    continue
                if position<minimum:
                    break
                if position not in found:
                    found[position]=(value,at-position,depth)
                if len(found)==width:
                    return list(found.values())
        return list(found.values())
