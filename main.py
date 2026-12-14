import os

TOK = {str(i).encode(): i for i in range(65)}
BITS = [1 << i for i in range(40)]


def components_bip(n, adj):
    # One BFS per component: extraction and bipartition colouring together.
    # Yields (component mask, left mask, right mask, is_bipartite).
    rest = (1 << n) - 1
    out = []
    while rest:
        start = rest & -rest
        left = start
        right = 0
        frontier = start
        visited = start
        side = 0
        bip = True
        while frontier:
            nb = 0
            m = frontier
            while m:
                l = m & -m
                nb |= adj[l.bit_length() - 1]
                m ^= l
            nb &= rest
            if bip:
                if side == 0:
                    if nb & left:
                        bip = False
                    new = nb & ~visited
                    right |= new
                else:
                    if nb & right:
                        bip = False
                    new = nb & ~visited
                    left |= new
            else:
                new = nb & ~visited
            visited |= new
            frontier = new
            side ^= 1
        out.append((visited, left, right, bip))
        rest &= ~visited
    return out


def matching_size(adj, left_mask, right_mask, n):
    if left_mask.bit_count() > right_mask.bit_count():
        left_mask, right_mask = right_mask, left_mask
    match_r = [-1] * n
    adjl = [None] * n
    lefts = []
    m = left_mask
    while m:
        l = m & -m
        v = l.bit_length() - 1
        m ^= l
        lefts.append(v)
        nb = adj[v] & right_mask
        lst = []
        while nb:
            l2 = nb & -nb
            lst.append(l2.bit_length() - 1)
            nb ^= l2
        adjl[v] = lst
    matched = [False] * n
    for v in lefts:
        for w in adjl[v]:
            if match_r[w] < 0:
                match_r[w] = v
                matched[v] = True
                break
    seen = [0] * n
    stamp = 0

    def try_k(v):
        for w in adjl[v]:
            if seen[w] == stamp:
                continue
            seen[w] = stamp
            if match_r[w] < 0 or try_k(match_r[w]):
                match_r[w] = v
                return True
        return False

    cnt = 0
    for x in match_r:
        if x >= 0:
            cnt += 1
    for v in lefts:
        if not matched[v]:
            stamp += 1
            if try_k(v):
                cnt += 1
    return cnt


def bbmc_alpha(adj, mask0, n):
    comp = [0] * n
    m = mask0
    while m:
        l = m & -m
        v = l.bit_length() - 1
        m ^= l
        comp[v] = (mask0 ^ adj[v]) & ~l
    p = mask0
    best = 0
    while p:
        l = p & -p
        best += 1
        p &= comp[l.bit_length() - 1]

    def expand(p, depth):
        nonlocal best
        if depth + p.bit_count() <= best:
            return
        vs = []
        cols = []
        uncolored = p
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                l = avail & -avail
                v = l.bit_length() - 1
                vs.append(v)
                cols.append(color)
                uncolored &= ~l
                avail &= ~(comp[v] | l)
        for i in range(len(vs) - 1, -1, -1):
            if depth + cols[i] <= best:
                return
            v = vs[i]
            newp = p & comp[v]
            if newp:
                expand(newp, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            p &= ~BITS[v]

    expand(mask0, 0)
    return best


def fold_alpha(adj, mask0):
    verts = []
    m = mask0
    while m:
        l = m & -m
        verts.append(l.bit_length() - 1)
        m ^= l
    verts.sort(key=lambda v: (adj[v] & mask0).bit_count())
    mask = mask0
    c = 0
    for v in verts:
        if mask >> v & 1:
            c += 1
            mask &= ~(adj[v] | (1 << v))
    best = [c]

    def f(adj, mask, cur):
        while True:
            if not mask:
                if cur > best[0]:
                    best[0] = cur
                return
            if cur + mask.bit_count() <= best[0]:
                return
            bv = -1
            bd = -1
            leaf = -1
            tri_pair = 0
            fold_v = -1
            fold_nb = 0
            m = mask
            while m:
                l = m & -m
                v = l.bit_length() - 1
                m ^= l
                nb = adj[v] & mask
                d = nb.bit_count()
                if d <= 1:
                    leaf = v
                    break
                if d == 2:
                    a = (nb & -nb).bit_length() - 1
                    b = (nb ^ (1 << a)).bit_length() - 1
                    if adj[a] >> b & 1:
                        tri_pair = (1 << a) | (1 << b)
                        break
                    if fold_v < 0:
                        fold_v = v
                        fold_nb = nb
                if d > bd:
                    bd = d
                    bv = v
            if leaf >= 0:
                cur += 1
                mask &= ~(adj[leaf] | (1 << leaf))
                continue
            if tri_pair:
                mask &= ~tri_pair
                continue
            if fold_v >= 0:
                a = (fold_nb & -fold_nb).bit_length() - 1
                b = (fold_nb ^ (1 << a)).bit_length() - 1
                new_adj = list(adj)
                nbset = (adj[a] | adj[b]) & mask & ~(fold_nb | (1 << fold_v))
                new_adj[fold_v] = nbset
                mm = nbset
                while mm:
                    l = mm & -mm
                    y = l.bit_length() - 1
                    mm ^= l
                    new_adj[y] = adj[y] | (1 << fold_v)
                f(new_adj, mask & ~fold_nb, cur + 1)
                return
            need = best[0] - cur
            cnt = 0
            mm = mask
            pruned = None
            while mm:
                cnt += 1
                if cnt > need:
                    pruned = False
                    break
                l = mm & -mm
                v = l.bit_length() - 1
                avail = mm & adj[v]
                mm &= ~l
                while avail:
                    l2 = avail & -avail
                    w = l2.bit_length() - 1
                    mm &= ~l2
                    avail &= adj[w]
                if cnt + mm.bit_count() <= need:
                    pruned = True
                    break
            if pruned is None:
                pruned = cnt <= need
            if pruned:
                return
            v = bv
            bit = 1 << v
            f(adj, mask & ~bit, cur)
            f(adj, mask & ~(adj[v] | bit), cur + 1)
            return

    f(adj, mask0, 0)
    return best[0]


def solve(n, adj):
    total = 0
    for cm, left, right, bip in components_bip(n, adj):
        if cm & (cm - 1) == 0:
            continue
        if bip:
            total += matching_size(adj, left, right, n)
            continue
        verts = []
        degs = []
        m = cm
        while m:
            l = m & -m
            v = l.bit_length() - 1
            m ^= l
            verts.append(v)
            degs.append((adj[v] & cm).bit_count())
        k = len(verts)
        degsum = sum(degs)
        if degsum <= 4 * k:
            total += k - fold_alpha(adj, cm)
        elif degsum <= 10 * k and k >= 28 and max(degs) - min(degs) >= 3:
            order = [v for _, v in sorted(zip(degs, verts))]
            pos = [0] * n
            for i, v in enumerate(order):
                pos[v] = i
            sub = [0] * k
            for i, v in enumerate(order):
                nb = adj[v] & cm
                s = 0
                while nb:
                    l = nb & -nb
                    s |= 1 << pos[l.bit_length() - 1]
                    nb ^= l
                sub[i] = s
            total += k - bbmc_alpha(sub, (1 << k) - 1, k)
        else:
            total += k - bbmc_alpha(adj, cm, n)
    return total


def main():
    try:
        name = os.listdir("/input")[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        outpath = "/output/" + (name[:-3] if name.endswith(".in") else name) + ".out"
    except (FileNotFoundError, NotADirectoryError, IndexError):
        import sys

        data = sys.stdin.buffer.read()
        outpath = None
    tokens = data.split()
    nums = list(map(TOK.get, tokens))
    t = nums[0]
    if t is None:
        t = int(tokens[0])
    i = 1
    answers = []
    for _ in range(t):
        n = nums[i]
        if n is None:
            n = int(tokens[i])
        m = nums[i + 1]
        if m is None:
            m = int(tokens[i + 1])
        i += 2
        adj = [0] * n
        seg = nums[i:i + 2 * m]
        i += 2 * m
        pairs = zip(seg[::2], seg[1::2])
        if m > n * (n - 1) // 2:
            pairs = set(pairs)
        for u, v in pairs:
            adj[u] |= BITS[v]
            adj[v] |= BITS[u]
        answers.append(str(solve(n, adj)))
    out = ("\n".join(answers) + "\n").encode()
    if outpath is None:
        import sys

        sys.stdout.buffer.write(out)
    else:
        with open(outpath, "wb") as fh:
            fh.write(out)


main()
