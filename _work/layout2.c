#include <stdio.h>
#include <stddef.h>
#include "z8_probe.h"
#define P(f) printf("%-32s off=%5zu size=%5zu\n", #f, offsetof(z8p_control_t,f), sizeof(((z8p_control_t*)0)->f))
int main(void){P(boot_ok);P(last_error);P(ipu_120_ptr);P(ipu_1a0_ptr);P(ipu_preview_valid);P(ipu_120);P(ipu_1a0);P(ipu_1a8);P(ipu_2c8);P(pub_sp);P(first_publish_cv);P(spawn_trigger_publish);P(publish_ctx_calls);P(midr_el1);P(last_result_ptr);return 0;}
