# Final refinement cell. Run after night_search.py in the same session (it reuses its definitions).
T1 = dict(A6, tie=False, bias=False)
T2 = dict(T1, n_head=4, lr_m=0.017, wd=0.3)
T3 = dict(T2, ff_mult=7, lr=0.002)
T4 = dict(A6, bigram=24)
PLANO = [(78, T1), (94, T2), (187, T3), (166, T3), (22, T4), (89, T1)]
PLANO += [(1000 + i, [T1, T2, T3, T4][i % 4]) for i in range(200)]

melhor, t0 = 0.0, perf_counter()
for num, c in PLANO:
    if perf_counter() - t0 > 12 * 60:
        break
    n_runs = num - 1
    r = run_cfg(c, "final")
    if isinstance(r, dict) and round(r["tokens_per_sec"], 2) >= TPS_OK and r["score"] > melhor:
        melhor = r["score"]
        write_submission(r, "s7_best.csv")
        print(f"\n>>>>> NOVO MELHOR: {melhor:.5f} salvo em s7_best.csv\n", flush=True)
print("fim | melhor:", round(melhor, 5))
