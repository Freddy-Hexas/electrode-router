"""Equivalent at-most-one rows covering a known physical conflict graph."""



def cover_conflict_edges(vertex_count, edges):
    """Cover every edge with verified cliques using integer bit sets.

    A row sum(x[i] for i in clique)<=1 is equivalent, for binary x, to
    the pair rows of that clique. Every added row is a clique of INPUT
    edges; every input edge is covered. Geometry is neither inferred nor
    weakened here. The cover need not be minimum to reduce matrix storage.
    """
    adjacency=[0]*vertex_count
    for left,right in edges:
        adjacency[left]|=1<<right;adjacency[right]|=1<<left
    pending=adjacency.copy();pairs=set();cliques=[]
    for vertex in sorted(range(vertex_count),key=lambda v:(-adjacency[v].bit_count(),v)):
        while pending[vertex]:
            group=[vertex];available=pending[vertex]
            while available:
                low=available&-available;other=low.bit_length()-1
                group.append(other);available&=adjacency[other]
            mask=sum(1<<i for i in group)
            for member in group:pending[member]&=~mask
            if len(group)==2:pairs.add(tuple(sorted(group)))
            else:cliques.append(group)
    return pairs,cliques,{'physical_conflict_pairs':len(edges),
        'pair_rows':len(pairs),'clique_rows':len(cliques),
        'matrix_rows':len(pairs)+len(cliques),
        'nonzero_coefficients':2*len(pairs)+sum(map(len,cliques)),
        'binary_feasible_set_preserved':True}
