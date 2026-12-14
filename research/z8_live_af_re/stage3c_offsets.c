#include <stdio.h>
#include <stddef.h>
#include "z8_bird_refine_hook.h"
int main(){
 printf("size=%zu flags=%zu roi=%zu infer=%zu snapshots=%zu magic=%zu\n", sizeof(z8_br_telemetry_t), offsetof(z8_br_telemetry_t, flags), offsetof(z8_br_telemetry_t, roi_input_ptr), offsetof(z8_br_telemetry_t, infer_result), offsetof(z8_br_telemetry_t, snapshots), offsetof(z8_br_telemetry_t, magic));
 printf("total=%zu bird=%zu infer_calls=%zu infer_ok=%zu last_status=%zu last_crc=%zu snapcount=%zu snapidx=%zu lastsidx=%zu\n", offsetof(z8_br_telemetry_t,total_calls), offsetof(z8_br_telemetry_t,bird_slot_hits), offsetof(z8_br_telemetry_t,infer_calls), offsetof(z8_br_telemetry_t,infer_ok), offsetof(z8_br_telemetry_t,last_status), offsetof(z8_br_telemetry_t,last_output_crc32), offsetof(z8_br_telemetry_t,snapshot_count), offsetof(z8_br_telemetry_t,snapshot_index), offsetof(z8_br_telemetry_t,last_snapshot_index));
 return 0;
}
