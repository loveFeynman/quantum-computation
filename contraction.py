def precalculate_contraction(contractions, temps, flexible_bits: list[int]):
    start_time = time.time()
    _tensordot = get_lib_fn('torch', "tensordot")
    flexible_bits = flexible_bits[20:]
    temp_contractions = [*contractions]
    precalculated_temps = {**temps}
    uncalculated_contractions = []

    for (idx, contraction) in enumerate(temp_contractions):
        # append only those contractions that include flexible bits
        (p, l, r, tdot, arg, perm) = contraction
        if (l is None) and (r is None):
            continue
        if any(l.union(r).intersection(bit) for bit in flexible_bits):
            uncalculated_contractions.append(contraction)
            continue
        # if contraction does not include flexible bits, we can precalculate it
        l_array = precalculated_temps.pop(l)
        r_array = precalculated_temps.pop(r)
        if tdot:
            p_array = _tensordot(
                l_array, r_array, arg
            )
            if perm:
                p_array = do("transpose", p_array, perm, like='torch')
        else:
            p_array = _einsum_single(arg, l_array, r_array, backend='torch')
        # insert the new intermediate array
        precalculated_temps[p] = p_array

        print(p_array.flatten()[0].item())
    print(f"Precalculation took {time.time() - start_time:.2f} seconds.")
    return uncalculated_contractions, precalculated_temps

precalculate_cache: dict[str, (list, dict)] = {}
def get_precalculated_contraction(contractions, temps, bitstring_start_idx: int, bitstring: str, chunk_bits: int, tail_bits: int, backend='torch'):
    global precalculate_cache

    keys_to_delete = []
    for key in precalculate_cache.keys():
        if bitstring.startswith(key) is False:
            keys_to_delete.append(key)
    if keys_to_delete:
        do_gc = False
        for key in keys_to_delete:
            if len(key) <= 24:
                do_gc = True
            del precalculate_cache[key]
        if do_gc:
            gc.collect()

    KEY_BITSTRING = bitstring[:-tail_bits]

    _tensordot = get_lib_fn(backend, "tensordot")

    flexible_bits = [frozenset([bitstring_start_idx + chunk_bits + idx]) for idx in range(len(bitstring) - chunk_bits)]

    for idx in range(len(bitstring) - chunk_bits - tail_bits + 1):
        calculated_contractions, precalculated_temps = precalculate_cache.get(bitstring[:-idx-tail_bits], (None, None))
        if calculated_contractions is not None:
            break
    if calculated_contractions is None:
        calculated_contractions = [*contractions]
        precalculated_temps = {**temps}
    for key in precalculated_temps.keys():
        if key in temps:
            precalculated_temps[key] = temps[key]
    while precalculate_cache.get(KEY_BITSTRING, None) is None:
        # print('start precalculate', KEY_BITSTRING)
        uncalculated_contractions = []
        for (idx, contraction) in enumerate(calculated_contractions):
        # for (idx, contraction) in tqdm.tqdm(enumerate(calculated_contractions)):
            (p, l, r, tdot, arg, perm) = contraction
            if (l is None) and (r is None):
                continue
            if any(l.union(r).intersection(bit) for bit in flexible_bits):
                uncalculated_contractions.append(contraction)
                continue
            l_array = precalculated_temps.pop(l)
            r_array = precalculated_temps.pop(r)
            p_array = _tensordot(
                l_array, r_array, arg
            )
            precalculated_temps[p] = p_array
        # print(f"Precalculated {bitstring[:-len(flexible_bits)]}")
        flexible_idx = [idx for idx in sorted([list(x[2])[0] for x in uncalculated_contractions]) if 390<=idx<=427]
        if set(flexible_idx) == set([[*x][0] for x in flexible_bits]):
            precalculate_cache[bitstring[:-len(flexible_bits)]] = ([*uncalculated_contractions], {**precalculated_temps})
            # print(f"Precalculateds: {len(precalculate_cache)}")
        calculated_contractions = uncalculated_contractions

        if len(flexible_bits) == tail_bits:
            break        
        flexible_bits.pop(0)

    for idx in range(len(bitstring) - chunk_bits - tail_bits + 1):
        calculated_contractions, precalculated_temps = precalculate_cache.get(bitstring[:-idx-tail_bits], (None, None))
        if calculated_contractions is not None:
            break
    return calculated_contractions, precalculated_temps

def calculate_contraction(rqc, pqc, contractions, bitstrings: list[str]):
    backend = 'torch'

    _einsum = get_lib_fn(backend, "einsum")
    _tensordot = get_lib_fn(backend, "tensordot")

    zero_tensor_1 = do("zeros", (1, 2), like=backend, dtype="complex64")
    zero_tensor_1[0, 0] = 1.0 - 0.0j
    zero_tensor_1 = zero_tensor_1.to('cpu')
    zero_tensor_2 = do("zeros", (1, 1, 2), like=backend, dtype="complex64")
    zero_tensor_2[0, 0, 0] = 1.0 - 0.0j
    zero_tensor_2 = zero_tensor_2.to('cpu')
    one_tensor_1 = do("zeros", (1, 2), like=backend, dtype="complex64")
    one_tensor_1[0, 1] = 1.0 - 0.0j
    one_tensor_1 = one_tensor_1.to('cpu')
    one_tensor_2 = do("zeros", (1, 1, 2), like=backend, dtype="complex64")
    one_tensor_2[0, 0, 1] = 1.0 - 0.0j
    one_tensor_2 = one_tensor_2.to('cpu')

    BITSTRING_LENGTH = len(bitstrings[0])
    CHUNK_BITS = 13
    TAIL_BITS = int((BITSTRING_LENGTH - 32) * 1.5)

    new_contractions = []
    origin_temps = {}
    for idx in range(BITSTRING_LENGTH):
        if idx == 0 or idx == BITSTRING_LENGTH - 1:
            origin_temps[frozenset([idx])] = zero_tensor_1
        else:
            origin_temps[frozenset([idx])] = zero_tensor_2
        new_contractions.append([
            frozenset([x for x in range(idx)]),
            frozenset([x for x in range(idx)]),
            frozenset([idx]),
            True,
        ])
    base_idx = len(origin_temps)
    for idx in range(len(rqc)):
        origin_temps[frozenset([base_idx + idx])] = rqc[idx]
    base_idx = len(origin_temps)
    for idx in range(BITSTRING_LENGTH):
        if idx == 0 or idx == BITSTRING_LENGTH - 1:
            origin_temps[frozenset([base_idx + idx])] = one_tensor_1
        else:
            origin_temps[frozenset([base_idx + idx])] = one_tensor_2
    base_idx = len(origin_temps)
    for idx in range(len(pqc)):
        origin_temps[frozenset([base_idx + idx])] = pqc[idx]

    BITSTRING_START_IDX = BITSTRING_LENGTH + len(rqc)

    bitstring_bits = [frozenset([idx + BITSTRING_START_IDX]) for idx in range(BITSTRING_LENGTH)]
    results = []

    for j, bit in enumerate(bitstrings[0]):
        if bit == "0":
            origin_temps[bitstring_bits[j]] = zero_tensor_1 if (j == 0 or j == BITSTRING_LENGTH - 1) else zero_tensor_2
        else:
            origin_temps[bitstring_bits[j]] = one_tensor_1 if (j == 0 or j == BITSTRING_LENGTH - 1) else one_tensor_2

    for bitstring in tqdm.tqdm(bitstrings):
        temps = {key: value.to(torch.complex64) for key, value in origin_temps.items()}
        for j, bit in enumerate(bitstring):
            if bit == "0":
                temps[bitstring_bits[j]] = zero_tensor_1 if (j == 0 or j == BITSTRING_LENGTH - 1) else zero_tensor_2
            else:
                temps[bitstring_bits[j]] = one_tensor_1 if (j == 0 or j == BITSTRING_LENGTH - 1) else one_tensor_2
        
        precalculated_contractions, _precalculated_temps = get_precalculated_contraction(contractions, temps, BITSTRING_START_IDX, bitstring, CHUNK_BITS, TAIL_BITS)
        precalculated_temps = {key: value.to(torch.complex64) for key, value in _precalculated_temps.items()}

        for j, bit in enumerate(bitstring):
            if bit == "0":
                precalculated_temps[bitstring_bits[j]] = zero_tensor_1 if (j == 0 or j == BITSTRING_LENGTH - 1) else zero_tensor_2
            else:
                precalculated_temps[bitstring_bits[j]] = one_tensor_1 if (j == 0 or j == BITSTRING_LENGTH - 1) else one_tensor_2

        for p, l, r, tdot, arg, perm in precalculated_contractions:
            if (l is None) and (r is None):
                precalculated_temps[p] = _einsum(arg, precalculated_temps[p])
                continue

            l_array = precalculated_temps.pop(l)
            r_array = precalculated_temps.pop(r)

            p_array = _tensordot(l_array, r_array, arg)

            precalculated_temps[p] = p_array
        # print(bitstring, precalculated_temps[p])
        results.append(precalculated_temps[p])
            
    result_abs_val = [float(abs(x) ** 2) for x in results]

    # index of the maximum value
    max_index = result_abs_val.index(max(result_abs_val))
    mean_val = sum(result_abs_val) / len(result_abs_val)

    sorted_vals = sorted(result_abs_val, reverse=True)
    print(f"Top 5 probabilities: {sorted_vals[:5]}")

    return bitstrings[max_index], result_abs_val[max_index], mean_val