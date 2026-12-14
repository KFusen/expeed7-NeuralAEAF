#include <stdio.h>
#include <stddef.h>
#include "z8_probe.h"

#define O(f) printf("%-42s %5zu  0x%04zX  size=%zu\n", #f, \
                    offsetof(z8p_control_t, f), offsetof(z8p_control_t, f), \
                    sizeof(((z8p_control_t *)0)->f))
#define OS(t, f) printf("%-30s.%-20s %5zu size=%zu\n", #t, #f, \
                        offsetof(t, f), sizeof(((t *)0)->f))

int main(void)
{
    printf("sizeof control=%zu\n", sizeof(z8p_control_t));
    printf("sizeof af=%zu l2=%zu b2p=%zu r5=%zu r16=%zu\n",
           sizeof(z8p_af_t), sizeof(z8p_l2_state_t), sizeof(z8p_b2_state_t),
           sizeof(z8p_r5_theme_t), sizeof(z8p_r16_state_t));
    O(bench_570); O(bench_slim); O(boot_ok);
    O(af); O(r16); O(latest_box_seqlock); O(slim_smp_spawned);
    O(veto_smp_spawned); O(l2); O(b2p); O(r5_theme);
    printf("latest_box_result %zu latest_box_valid %zu latest_box_seq %zu "
           "latest_box_cv %zu latest_box_seqlock %zu\n",
           offsetof(z8p_control_t, latest_box_result),
           offsetof(z8p_control_t, latest_box_valid),
           offsetof(z8p_control_t, latest_box_seq),
           offsetof(z8p_control_t, latest_box_cv),
           offsetof(z8p_control_t, latest_box_seqlock));
    OS(z8p_af_t, ff); OS(z8p_af_t, stats); OS(z8p_af_t, ai_cache_ptr);
    OS(z8p_af_t, af_file_last_cv); OS(z8p_af_t, pending);
    OS(z8p_af_t, veto); OS(z8p_af_t, veto_streak);
    OS(z8p_af_t, veto_worker_alive); OS(z8p_af_t, slim_cpu);
    printf("b2p end=%zu\n",
           offsetof(z8p_control_t, b2p) + sizeof(z8p_b2_state_t));
    printf("r16 end=%zu\n",
           offsetof(z8p_control_t, r16) + sizeof(z8p_r16_state_t));
    printf("sizeof b2_reid=%zu b2_people_snap=%zu l2=%zu\n",
           sizeof(z8p_b2_reid_t), sizeof(z8p_b2_people_snap_t),
           sizeof(z8p_l2_state_t));
    return 0;
}
