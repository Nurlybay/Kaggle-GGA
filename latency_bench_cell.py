# Latency benchmark cell for the coach-actor notebook (Kaggle only, needs the GPU and the SGLang server).
#
# How it was used:
#   1. In cell 6 set FULL_COMMIT = True so the model server is started in a normal commit run.
#   2. Paste this cell BEFORE the final "Serve" cell (the one that calls GGAInferenceServer().run()).
#   3. Run, read the three result lines.
#   4. Afterwards: set FULL_COMMIT = False again and DELETE this cell. It waits up to 30 minutes for the
#      model, which would break the 15 minute "server must be up" limit in a competition rerun.
#
# It relies on names defined by the notebook: MANAGER, SYSTEM_ACT, SYSTEM_PLAN, T, grid_overlay, Image, time.
import threading

ok = MANAGER.wait_until(30 * 60)
print('model ready:', ok)


def rand_img():
    return grid_overlay(Image.effect_noise((640, 480), 40).convert('RGB'))


ACT_PROMPT = 'Game: test.\nThe screenshot is NOW. Your commands:'


def act_call():
    return MANAGER.generate(SYSTEM_ACT, [rand_img()], ACT_PROMPT, '', T('ACT_MAX_TOKENS'), 'line')


def coach_call():
    # like the notebook: 3 images, prefill 'SCREEN:', up to PLAN_MAX_TOKENS tokens
    return MANAGER.generate(SYSTEM_PLAN, [rand_img() for _ in range(3)],
                            'Game: test.\nDescribe the screen and make a plan.',
                            'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan')


def measure(n=50):
    times, fails, lens = [], 0, []
    for _ in range(n):
        try:
            t0 = time.perf_counter()
            out = act_call()
            times.append(time.perf_counter() - t0)
            lens.append(len(out))
        except Exception as e:
            fails += 1            # failed calls are counted, not dropped (survivorship bias)
            print('actor error:', repr(e)[:120])
    return times, fails, lens


def report(name, times, fails, lens):
    if not times:
        print(f'{name}: no successful calls, failed={fails}')
        return
    t = sorted(times)
    print(f'{name}: n={len(t)} p50={t[len(t)//2]:.2f} p95={t[int(len(t)*0.95)]:.2f} '
          f'max={t[-1]:.2f} failed={fails} avg_reply_chars={sum(lens)/len(lens):.0f}')


if ok:
    act_call()    # warm-up, not measured
    coach_call()

    # 1) the actor alone
    report('quiet ', *measure())

    # 2) the actor while the coach keeps the server busy in a background thread
    stop = threading.Event()
    coach_times = []

    def coach_load():
        while not stop.is_set():
            try:
                t0 = time.perf_counter()
                coach_call()
                coach_times.append(time.perf_counter() - t0)
            except Exception as e:
                print('coach error:', repr(e)[:120])

    th = threading.Thread(target=coach_load, daemon=True)
    th.start()
    time.sleep(1)             # let the coach occupy the server first
    report('loaded', *measure())
    stop.set()
    th.join(timeout=60)
    if coach_times:
        print(f'coach: n={len(coach_times)} avg={sum(coach_times)/len(coach_times):.2f}s')
