#include <stdio.h>
#include <stddef.h>
#include "z8_probe.h"
#define P(f) printf("%-32s off=%5zu size=%5zu\n", #f, offsetof(z8p_control_t,f), sizeof(((z8p_control_t*)0)->f))
int main(void){
 printf("control=%zu af=%zu l2=%zu b2p=%zu r5=%zu r16=%zu r19=%zu\n", sizeof(z8p_control_t), sizeof(z8p_af_t), sizeof(z8p_l2_state_t), sizeof(z8p_b2_state_t), sizeof(z8p_r5_theme_t), sizeof(z8p_r16_state_t), sizeof(z8p_r19_state_t));
 P(ipu_120_ptr);P(ipu_1a0_ptr);P(ipu_120);P(ipu_1a0);P(ipu_1a8);P(ipu_2c8);
 P(latest_live_result);P(crops_done);P(latest_box_result);P(af);P(r16);P(l2);P(b2p);P(r5_theme);
 return 0;
}
