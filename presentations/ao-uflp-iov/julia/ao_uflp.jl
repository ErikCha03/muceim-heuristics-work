"""
Implementación nativa en Julia de Martins et al. (Networks):
- Heurística constructiva de cierre por ahorros + Biased-Randomization Geom(beta) (Pseudocode 1)
- Framework Agile Optimization (AO): 1 hilo determinista (beta = 1) + 128 hilos BR (129 hilos)
- Mejora ágil: AO + Elite LS (Top-8 con búsqueda local Add / Drop / 1-Swap)
- Paralelismo nativo multi-hilo con `Threads.@threads` (lanzar con `julia --threads=auto`)

Uso:
    julia --threads=auto julia/ao_uflp.jl 500-10 1000-10 2000-10 3000-10
    julia --threads=auto julia/ao_uflp.jl --csv results/julia_benchmark.csv 500-10 1000-10 ...
"""

using LinearAlgebra
using Printf
using Random
using Statistics

struct UFLPInstance
    name::String
    opening_costs::Vector{Float64}
    assignment_costs::Matrix{Float64} # m x n (column-major: C[i, j] contiguo en i)
end

struct InitialState
    best1::Vector{Int32}
    cost1::Vector{Float64}
    best2::Vector{Int32}
    cost2::Vector{Float64}
    savings::Vector{Float64}
end

"""Carga una instancia MED generada en data/<name>.txt (formato MED_COORDS o UflLib)."""
function load_med_instance(name::String, data_dir::String)::UFLPInstance
    path = joinpath(data_dir, "$(name).txt")
    open(path, "r") do io
        header = strip(readline(io))
        if startswith(header, "MED_COORDS")
            meta = split(strip(readline(io)))
            n = parse(Int, meta[1])
            f_val = parse(Float64, meta[2])
            xs = Vector{Float64}(undef, n)
            ys = Vector{Float64}(undef, n)
            @inbounds for r in 1:n
                parts = split(strip(readline(io)))
                xs[r] = parse(Float64, parts[2])
                ys[r] = parse(Float64, parts[3])
            end
            C = Matrix{Float64}(undef, n, n)
            @inbounds for j in 1:n
                xj = xs[j]
                yj = ys[j]
                for i in 1:n
                    dx = xs[i] - xj
                    dy = ys[i] - yj
                    C[i, j] = sqrt(dx * dx + dy * dy)
                end
            end
            return UFLPInstance(name, fill(f_val, n), C)
        else
            meta = split(strip(readline(io)))
            m = parse(Int, meta[1])
            n = parse(Int, meta[2])
            f_costs = Vector{Float64}(undef, m)
            C = Matrix{Float64}(undef, m, n)
            @inbounds for i in 1:m
                parts = split(strip(readline(io)))
                f_costs[i] = parse(Float64, parts[2])
                for j in 1:n
                    C[i, j] = parse(Float64, parts[2 + j])
                end
            end
            return UFLPInstance(name, f_costs, C)
        end
    end
end

"""Precalcula (best1, cost1, best2, cost2, savings) con todas las instalaciones abiertas."""
function precompute_initial_state(inst::UFLPInstance)::InitialState
    C = inst.assignment_costs
    f_costs = inst.opening_costs
    m, n = size(C)

    best1 = Vector{Int32}(undef, n)
    cost1 = Vector{Float64}(undef, n)
    best2 = Vector{Int32}(undef, n)
    cost2 = Vector{Float64}(undef, n)
    savings = copy(f_costs)

    @inbounds for j in 1:n
        f1 = Int32(1)
        c1 = Inf
        f2 = Int32(1)
        c2 = Inf
        for i in 1:m
            v = C[i, j]
            if v < c1
                c2 = c1
                f2 = f1
                c1 = v
                f1 = Int32(i)
            elseif v < c2
                c2 = v
                f2 = Int32(i)
            end
        end
        best1[j] = f1
        cost1[j] = c1
        best2[j] = f2
        cost2[j] = c2
        savings[f1] -= (c2 - c1)
    end
    return InitialState(best1, cost1, best2, cost2, savings)
end

"""Ordena candidates[1:sz] en orden descendente de savings[f] in-place."""
@inline function sort_candidates_desc!(
    candidates::Vector{Int32},
    sz::Int,
    savings::Vector{Float64},
)
    sort!(view(candidates, 1:sz); by = f -> -(@inbounds savings[f]), alg = MergeSort)
    return nothing
end

"""Núcleo de Pseudocode 1 (BR-Savings) con actualización incremental de ahorros."""
function br_savings_kernel(
    opening_costs::Vector{Float64},
    C::Matrix{Float64},
    init::InitialState,
    beta::Float64,
    seed::UInt64,
)::Tuple{BitVector, Float64}
    rng = Xoshiro(seed)
    m, n = size(C)

    best1 = copy(init.best1)
    cost1 = copy(init.cost1)
    best2 = copy(init.best2)
    cost2 = copy(init.cost2)
    savings = copy(init.savings)

    open_mask = trues(m)
    open_count = m
    open_list = collect(Int32(1):Int32(m))
    pos_in_open = collect(Int32(1):Int32(m))

    candidates = collect(Int32(1):Int32(m))
    cand_size = m
    sort_candidates_desc!(candidates, cand_size, savings)

    log_one_minus_beta = (0.0 < beta < 1.0) ? log(1.0 - beta) : 0.0

    @inbounds while cand_size > 0 && open_count > 1
        if beta >= 1.0 || cand_size == 1
            pos = 1
        elseif beta <= 0.0
            pos = rand(rng, 1:cand_size)
        else
            u = rand(rng)
            pos = (floor(Int, log(1.0 - u) / log_one_minus_beta) % cand_size) + 1
        end

        f = candidates[pos]
        saving_cost = savings[f]

        # Eliminar f de L preservando orden
        for k in pos:(cand_size - 1)
            candidates[k] = candidates[k + 1]
        end
        cand_size -= 1

        if saving_cost > 0.0
            # Cerrar f en O(1)
            open_mask[f] = false
            idx_open = pos_in_open[f]
            last_f = open_list[open_count]
            open_list[idx_open] = last_f
            pos_in_open[last_f] = idx_open
            open_count -= 1

            # Reasignar clientes afectados y actualizar ahorros
            for j in 1:n
                if best1[j] == f
                    new_f1 = best2[j]
                    new_c1 = cost2[j]
                    best1[j] = new_f1
                    cost1[j] = new_c1

                    if open_count == 1
                        best2[j] = new_f1
                        cost2[j] = new_c1
                    else
                        new_f2 = Int32(-1)
                        new_c2 = Inf
                        for k in 1:open_count
                            cand_f = open_list[k]
                            if cand_f != new_f1
                                val = C[cand_f, j]
                                if val < new_c2
                                    new_c2 = val
                                    new_f2 = cand_f
                                end
                            end
                        end
                        best2[j] = new_f2
                        cost2[j] = new_c2
                        savings[new_f1] -= (new_c2 - new_c1)
                    end
                elseif best2[j] == f && open_count > 1
                    f1_keep = best1[j]
                    old_c2 = cost2[j]
                    new_f2 = Int32(-1)
                    new_c2 = Inf
                    for k in 1:open_count
                        cand_f = open_list[k]
                        if cand_f != f1_keep
                            val = C[cand_f, j]
                            if val < new_c2
                                new_c2 = val
                                new_f2 = cand_f
                            end
                        end
                    end
                    best2[j] = new_f2
                    cost2[j] = new_c2
                    savings[f1_keep] -= (new_c2 - old_c2)
                end
            end

            if cand_size > 1
                sort_candidates_desc!(candidates, cand_size, savings)
            end
        end
    end

    total_open = 0.0
    @inbounds for k in 1:open_count
        total_open += opening_costs[open_list[k]]
    end
    total_assign = 0.0
    @inbounds for j in 1:n
        total_assign += cost1[j]
    end
    return open_mask, total_open + total_assign
end

"""Recalcula (best1, cost1, best2, cost2) dado open_mask."""
function eval_recompute_top2!(
    best1::Vector{Int32},
    cost1::Vector{Float64},
    best2::Vector{Int32},
    cost2::Vector{Float64},
    open_list::Vector{Int32},
    C::Matrix{Float64},
    open_mask::BitVector,
)::Int
    m, n = size(C)
    open_count = 0
    @inbounds for i in 1:m
        if open_mask[i]
            open_count += 1
            open_list[open_count] = Int32(i)
        end
    end
    @inbounds for j in 1:n
        f1 = Int32(-1)
        c1 = Inf
        f2 = Int32(-1)
        c2 = Inf
        for k in 1:open_count
            f = open_list[k]
            val = C[f, j]
            if val < c1
                c2 = c1
                f2 = f1
                c1 = val
                f1 = f
            elseif val < c2
                c2 = val
                f2 = f
            end
        end
        best1[j] = f1
        cost1[j] = c1
        best2[j] = f2
        cost2[j] = c2
    end
    return open_count
end

"""Búsqueda local rápida Drop -> Add -> 1-Swap acotado (idéntica a ao_enhanced.py)."""
function local_search_add_drop_swap(
    opening_costs::Vector{Float64},
    C::Matrix{Float64},
    open_mask_in::BitVector;
    max_iters::Int = 10,
    max_swap_candidates::Int = 20,
)::Tuple{BitVector, Float64}
    m, n = size(C)
    open_mask = copy(open_mask_in)
    best1 = Vector{Int32}(undef, n)
    cost1 = Vector{Float64}(undef, n)
    best2 = Vector{Int32}(undef, n)
    cost2 = Vector{Float64}(undef, n)
    open_list = Vector{Int32}(undef, m)

    drop_saving = Vector{Float64}(undef, m)
    add_gain = Vector{Float64}(undef, m)
    closed_idx = Vector{Int32}(undef, m)
    extra_by_out = Vector{Float64}(undef, m)

    open_count = eval_recompute_top2!(best1, cost1, best2, cost2, open_list, C, open_mask)

    @inbounds for _ in 1:max_iters
        improved = false

        # 1) DROP
        if open_count > 1
            fill!(drop_saving, 0.0)
            for k in 1:open_count
                f = open_list[k]
                drop_saving[f] = opening_costs[f]
            end
            for j in 1:n
                drop_saving[best1[j]] -= (cost2[j] - cost1[j])
            end
            best_drop = Int32(-1)
            best_drop_gain = 1e-9
            for k in 1:open_count
                f = open_list[k]
                if drop_saving[f] > best_drop_gain
                    best_drop_gain = drop_saving[f]
                    best_drop = f
                end
            end
            if best_drop != -1
                open_mask[best_drop] = false
                open_count = eval_recompute_top2!(best1, cost1, best2, cost2, open_list, C, open_mask)
                improved = true
                continue
            end
        end

        # 2) ADD
        fill!(add_gain, -Inf)
        best_add = Int32(-1)
        best_add_val = 1e-9
        n_closed = 0
        for i in 1:m
            if !open_mask[i]
                gain = -opening_costs[i]
                for j in 1:n
                    diff = cost1[j] - C[i, j]
                    if diff > 0.0
                        gain += diff
                    end
                end
                add_gain[i] = gain
                n_closed += 1
                closed_idx[n_closed] = Int32(i)
                if gain > best_add_val
                    best_add_val = gain
                    best_add = Int32(i)
                end
            end
        end
        if best_add != -1
            open_mask[best_add] = true
            open_count = eval_recompute_top2!(best1, cost1, best2, cost2, open_list, C, open_mask)
            improved = true
            continue
        end

        # 3) 1-SWAP acotado a las top-K cerradas por add_gain
        if n_closed > 0 && open_count > 0
            k_cand = min(n_closed, max_swap_candidates)
            partialsort!(view(closed_idx, 1:n_closed), 1:k_cand; by = i -> -add_gain[i])

            best_swap_out = Int32(-1)
            best_swap_in = Int32(-1)
            best_swap_gain = 1e-9

            for idx_in in 1:k_cand
                i_in = closed_idx[idx_in]
                base_gain = -opening_costs[i_in]
                fill!(extra_by_out, 0.0)
                for j in 1:n
                    d_in = C[i_in, j]
                    c1 = cost1[j]
                    if d_in < c1
                        base_gain += (c1 - d_in)
                        c_old_after_in = d_in
                    else
                        c_old_after_in = c1
                    end
                    c2 = cost2[j]
                    c_new = d_in < c2 ? d_in : c2
                    extra_by_out[best1[j]] -= (c_new - c_old_after_in)
                end
                for idx_out in 1:open_count
                    i_out = open_list[idx_out]
                    total_gain = base_gain + opening_costs[i_out] + extra_by_out[i_out]
                    if total_gain > best_swap_gain
                        best_swap_gain = total_gain
                        best_swap_out = i_out
                        best_swap_in = i_in
                    end
                end
            end

            if best_swap_out != -1
                open_mask[best_swap_out] = false
                open_mask[best_swap_in] = true
                open_count = eval_recompute_top2!(best1, cost1, best2, cost2, open_list, C, open_mask)
                improved = true
            end
        end

        if !improved
            break
        end
    end

    total_open = 0.0
    @inbounds for k in 1:open_count
        total_open += opening_costs[open_list[k]]
    end
    total_assign = 0.0
    @inbounds for j in 1:n
        total_assign += cost1[j]
    end
    return open_mask, total_open + total_assign
end

"""Valida exactamente una solución de UFLP frente a las ecuaciones (1)-(5)."""
function validate_solution(inst::UFLPInstance, open_mask::BitVector, reported_cost::Float64)
    open_idx = findall(open_mask)
    @assert !isempty(open_idx) "Debe haber al menos una instalación abierta"
    total_open = sum(inst.opening_costs[open_idx])
    total_assign = 0.0
    C = inst.assignment_costs
    _, n = size(C)
    @inbounds for j in 1:n
        best = Inf
        for i in open_idx
            v = C[i, j]
            if v < best
                best = v
            end
        end
        total_assign += best
    end
    expected = total_open + total_assign
    @assert abs(expected - reported_cost) <= 1e-5 * max(1.0, abs(expected)) "Cost mismatch: $reported_cost vs $expected"
end

"""Ejecuta Paper AO (129 hilos) + opcionalmente Elite LS (Top-K) en paralelo o secuencial."""
function run_ao_julia(
    inst::UFLPInstance;
    n_br_threads::Int = 128,
    beta_low::Float64 = 0.4,
    beta_high::Float64 = 0.8,
    seed::Int = 42,
    elite_k::Int = 0,
    parallel::Bool = true,
    ls_max_iters::Int = 10,
    ls_swap_cands::Int = 20,
)
    rng = Xoshiro(seed)
    n_threads = n_br_threads + 1
    betas = Vector{Float64}(undef, n_threads)
    seeds = Vector{UInt64}(undef, n_threads)
    betas[1] = 1.0
    seeds[1] = UInt64(seed)
    for t in 2:n_threads
        betas[t] = beta_low + (beta_high - beta_low) * rand(rng)
        seeds[t] = rand(rng, UInt64)
    end

    t0 = time_ns()
    init = precompute_initial_state(inst)

    costs = Vector{Float64}(undef, n_threads)
    masks = Vector{BitVector}(undef, n_threads)
    thread_times = Vector{Float64}(undef, n_threads)

    if parallel
        Threads.@threads for t in 1:n_threads
            ts = time_ns()
            m_t, c_t = br_savings_kernel(inst.opening_costs, inst.assignment_costs, init, betas[t], seeds[t])
            masks[t] = m_t
            costs[t] = c_t
            thread_times[t] = (time_ns() - ts) * 1e-9
        end
    else
        for t in 1:n_threads
            ts = time_ns()
            m_t, c_t = br_savings_kernel(inst.opening_costs, inst.assignment_costs, init, betas[t], seeds[t])
            masks[t] = m_t
            costs[t] = c_t
            thread_times[t] = (time_ns() - ts) * 1e-9
        end
    end

    best_idx = argmin(costs)
    best_cost = costs[best_idx]
    best_mask = masks[best_idx]

    if elite_k > 0
        k = min(elite_k, n_threads)
        top_idx = sortperm(costs)[1:k]
        e_costs = Vector{Float64}(undef, k)
        e_masks = Vector{BitVector}(undef, k)
        if parallel
            Threads.@threads for j in 1:k
                m_j, c_j = local_search_add_drop_swap(
                    inst.opening_costs,
                    inst.assignment_costs,
                    masks[top_idx[j]];
                    max_iters = ls_max_iters,
                    max_swap_candidates = ls_swap_cands,
                )
                e_masks[j] = m_j
                e_costs[j] = c_j
            end
        else
            for j in 1:k
                m_j, c_j = local_search_add_drop_swap(
                    inst.opening_costs,
                    inst.assignment_costs,
                    masks[top_idx[j]];
                    max_iters = ls_max_iters,
                    max_swap_candidates = ls_swap_cands,
                )
                e_masks[j] = m_j
                e_costs[j] = c_j
            end
        end
        be = argmin(e_costs)
        best_cost = e_costs[be]
        best_mask = e_masks[be]
    end

    elapsed_s = (time_ns() - t0) * 1e-9
    return (
        greedy_cost = costs[1],
        best_cost = best_cost,
        best_mask = best_mask,
        wall_clock_s = elapsed_s,
        slowest_thread_s = maximum(thread_times),
    )
end

function warmup!(data_dir::String)
    # Instancia sintética diminuta para disparar la compilación JIT antes de medir
    rng = Xoshiro(0)
    pts = rand(rng, 20, 2) .* 100.0
    C = [sqrt((pts[i, 1] - pts[j, 1])^2 + (pts[i, 2] - pts[j, 2])^2) for i in 1:20, j in 1:20]
    tiny = UFLPInstance("tiny", fill(50.0, 20), C)
    run_ao_julia(tiny; n_br_threads = 4, elite_k = 0, parallel = true)
    run_ao_julia(tiny; n_br_threads = 4, elite_k = 2, parallel = true)
    run_ao_julia(tiny; n_br_threads = 4, elite_k = 0, parallel = false)
end

function main()
    root_dir = dirname(@__DIR__)
    data_dir = joinpath(root_dir, "data")

    csv_path = ""
    instances = String[]
    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--csv" && i + 1 <= length(ARGS)
            csv_path = ARGS[i + 1]
            i += 2
        else
            push!(instances, ARGS[i])
            i += 1
        end
    end

    if isempty(instances)
        instances = ["500-10", "1000-10", "1500-10", "2000-10", "2500-10", "3000-10"]
    end

    warmup!(data_dir)
    n_hw_threads = Threads.nthreads()
    @printf("\n=== Julia %s (%d hilos nativos) — Benchmark AO y AO + Elite LS (Top-8) ===\n", VERSION, n_hw_threads)

    rows = String[]
    push!(rows, "instance,nodes,julia_threads,greedy_cost,ao_cost,elite8_cost,ao_seq_s,ao_par_s,elite8_par_s,ao_slowest_thread_s")

    for name in instances
        inst = load_med_instance(name, data_dir)
        m = length(inst.opening_costs)

        res_seq = run_ao_julia(inst; n_br_threads = 128, elite_k = 0, parallel = false)
        res_par = run_ao_julia(inst; n_br_threads = 128, elite_k = 0, parallel = true)
        res_el8 = run_ao_julia(inst; n_br_threads = 128, elite_k = 8, parallel = true)

        validate_solution(inst, res_par.best_mask, res_par.best_cost)
        validate_solution(inst, res_el8.best_mask, res_el8.best_cost)

        gap_ao = 100.0 * (res_par.best_cost - res_par.greedy_cost) / res_par.greedy_cost
        gap_el8 = 100.0 * (res_el8.best_cost - res_par.greedy_cost) / res_par.greedy_cost
        sp_par = res_seq.wall_clock_s / max(res_par.wall_clock_s, 1e-9)

        @printf(
            "%-10s | Greedy %10.0f | AO %10.0f (%5.2f%%) | Elite-8 %10.0f (%5.2f%%) | seq %5.2fs -> par %4.2fs (%.1fx) | Elite-8 %4.2fs\n",
            name, res_par.greedy_cost, res_par.best_cost, gap_ao, res_el8.best_cost, gap_el8,
            res_seq.wall_clock_s, res_par.wall_clock_s, sp_par, res_el8.wall_clock_s
        )
        push!(rows, @sprintf(
            "%s,%d,%d,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%.4f",
            name, m, n_hw_threads, res_par.greedy_cost, res_par.best_cost, res_el8.best_cost,
            res_seq.wall_clock_s, res_par.wall_clock_s, res_el8.wall_clock_s, res_par.slowest_thread_s
        ))
    end

    if !isempty(csv_path)
        mkpath(dirname(csv_path))
        open(csv_path, "w") do io
            for r in rows
                println(io, r)
            end
        end
    end
end

main()
