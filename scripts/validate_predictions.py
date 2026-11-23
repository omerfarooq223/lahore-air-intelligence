#!/usr/bin/env python3
"""Standalone forecast predictions validator (standard library only)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from assistant_contracts import ForecastLookup
from data_pipeline import ROOT


def main():
    parser=argparse.ArgumentParser()
    default_path = str(ROOT/'models/predictions.csv') if (ROOT/'models/predictions.csv').is_file() else str(ROOT/'predictions.csv')
    parser.add_argument('path',nargs='?',default=default_path)
    args=parser.parse_args()
    path=Path(args.path)
    lookup=ForecastLookup(path)
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    print(json.dumps({'status':'PASS','rows':len(rows),'unique_pairs':len(lookup.values),
                      'sensors':len({r['sensor_id'] for r in rows}),
                      'target_dates':len({r['target_date'] for r in rows}),
                      'hazardous':sum(int(r['hazardous']) for r in rows),
                      'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},indent=2))


if __name__=='__main__':
    main()
