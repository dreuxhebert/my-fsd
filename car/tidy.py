"""Lists recorded drive sessions, or removes one (rows and pictures; data.csv is backed up first).

python -m car.tidy             list sessions
python -m car.tidy <session>   remove a session
"""
import csv
import os
import shutil
import sys
from collections import Counter
from paths import DRIVES

PATH = os.path.join(DRIVES, "data.csv")

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
header, rows = rows[0], rows[1:]
sessions = Counter(row[0].split("/")[0] for row in rows)

if len(sys.argv) < 2:
    for name, count in sorted(sessions.items()):
        print(f"{name:32} {count:6} pictures  ({count / 600:.1f} min)")
    print(f"\ntotal: {len(rows)} pictures")
    sys.exit()

drop = sys.argv[1]
if drop not in sessions:
    sys.exit(f"no drive called {drop}. Run python -m car.tidy to see the list.")
shutil.copy(PATH, os.path.join(DRIVES, "data_backup.csv"))
keep = [row for row in rows if row[0].split("/")[0] != drop]
with open(PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(keep)
folder = os.path.join(DRIVES, drop)
if os.path.isdir(folder):
    shutil.rmtree(folder)
print(f"removed {drop}: {sessions[drop]} pictures. {len(keep)} left. Backup saved as data/drives/data_backup.csv")