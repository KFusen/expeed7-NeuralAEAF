import json
d = json.load(open('r20_clean_partC_card.json'))
print(d['status'], d['passed'], d['total'], d['failed'])
print(d['l2'])
print('ppl_ok', d['card'].get('ppl_probe_ok'))
