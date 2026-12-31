import mlx.core as mx, time
a = mx.random.normal((2048, 2048)); mx.eval(a)
for r in range(3):
    t = time.perf_counter()
    for _ in range(20): mx.eval(a @ a)
    print(f"{20*2*2048**3/(time.perf_counter()-t)/1e12:.2f} TFLOPS", end="  ")
print()
