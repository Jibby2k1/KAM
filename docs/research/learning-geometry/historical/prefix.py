def check_votes(row):
    result=[]
    for t in range(64,128):
        prefix=row[:t+1]
        slots=[j for j,x in enumerate(prefix[:-1]) if x==prefix[-1]]
        n=len(slots)
        if not n:
            result.append([0,0,0,0])
            continue
        for length in range(4,0,-1):
            win=[i for i,j in enumerate(slots) if j+1>=length and prefix[j+1-length:j+1]==prefix[-length:]]
            if win: break
        def vote(indices):
            return sum(prefix[slots[i]+1]==row[t+1] for i in indices)/len(indices)
        result.append([vote(range(n)),vote(win),vote([(i+n//2)%n for i in win]),length])
    return result
