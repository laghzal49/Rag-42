def my_split_span(source, start, end, max_chunk_size):
    pieces = []
    pos = start
    while end - pos >= max_chunk_size:
        # TODO
        window = source[pos : pos + max_chunk_size]
        if window.find("\n\n") != -1:
            cut = pos + window.find("\n\n") + 2
        elif window.find("\n") != -1:
            cut = pos + window.find("\n") + 1
        else:
            cut = pos + max_chunk_size
        pieces.append((pos, cut))
        pos = cut
    pieces.append((pos, end))
    return pieces


def my_fill_gaps(spans, source, max_chunk_size):
    """spans: sorted list of (start,end) tuples, non-overlapping.
    Returns a new list of spans that covers all of `source` —
    front gap, between-span gaps, and trailing gap all filled in,
    either by widening a neighboring span or (if too big) by
    calling split_span on the gap."""
    first_start, first_end = sorted(spans)[0]
    if first_start == 0:
        new_spans = [(first_start, first_end)]  # no front gap
    elif first_start <= max_chunk_size:
        new_spans = [(0, first_end)]  # glue front gap onto first span
    else:
        new_spans = [
            (0, first_start)
        ]  # front gap too big — its own chunk
        new_spans.append((first_start, first_end))
    for x1, y1 in spans[1:]:
        x2, y2 = new_spans[-1]
        z = y1 - x2
        if z <= max_chunk_size:
            new_spans[-1] = (x2, y1)
        else:
            gap_size = x1 - y2
            if gap_size > max_chunk_size:
                new_spans.extend(
                    split_span(source, y2, x1, max_chunk_size)
                )
            else:
                new_spans.append((y2, x1))
            new_spans.append((x1, y1))
    return new_spans


spans = [(9, 19)]
src = "# hello\n\nimport os\n"
result = my_fill_gaps(spans, src, 100)
assert result == [(0, 19)]  # front gap glued on since it's tiny
