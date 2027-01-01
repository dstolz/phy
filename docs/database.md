# Lab database

phy can list the sorted recordings that the lab's database knows, open one, and record each save
in the database. This is optional: it needs the `labdb` extra, and nothing about it happens unless
you use one of the three commands below. Opening a dataset with `phy template-gui params.py` works
exactly as it always has, and records nothing in the database.

```bash
phy db-browse      # choose a sorted recording and curate it
phy db-roots       # where the database's storage roots are on this computer
phy db-send        # send the saves that could not be sent yet
```

## Install

In a source checkout:

```bash
uv sync --dev --extra labdb
```

The extra installs the lab database's Python client and its browser. Without it, each of the three
commands prints one line that says so and stops.

The connection is the one every script of the lab uses: the host, database and login come from the
standard `PGHOST`, `PGDATABASE` and `PGUSER` environment variables and the PostgreSQL password
file. phy never stores any of them. You connect as yourself, with your own login.

## Map the storage roots

The database stores a file as a storage root and a path below it, for example `nas-main` and
`SUBJ-ID-0123/SUBJ-ID-0123_261210_141201/kilosort4/params.py`. Where a storage root is differs
from one computer to the next, so each computer keeps its own mapping:

```bash
phy db-roots nas-main /mnt/nas-main     # storage root nas-main is this folder here
phy db-roots                            # list the mapping
```

A storage root's folder normally holds a marker file, `.caraslabdb-root.json`, that names the
root. A folder whose marker names another root is refused. A folder with no marker is accepted,
and the command says that nothing confirms it.

## The browser

`phy db-browse` opens a table with one row per sorted recording. Type in the filter line to narrow
the rows, click a heading to sort, and press Enter or double-click a row to open it in the
Template GUI. When you close the GUI, the browser comes back with the rows read again. **Tags...**
changes the tags of the chosen rows' sessions; the database's own rules decide what is allowed.

Each value comes either from the database or from the files of the sort's folder on this computer:

| Column | From | What it is |
|---|---|---|
| Subject, Session, Recorded | database | the session of the recording and when it started |
| Sorter, Sorted | database | the sorter that made the sort and when it finished |
| Status | database | `Curated` when the database has a record of a save in phy for this sort, else `Sorted` |
| Curated, By, Saves | database | when the latest recorded save ended, who recorded it, and how many saves are recorded |
| Good, Multi, Unclassified, Noise | files | how many clusters carry each label |
| Labels from | files | whose labels the four numbers are |
| Storage root, Folder | database | where the sort is |
| Folder here | this computer | that folder on this computer |

The four unit counts are read from the sort's folder, a row at a time, for the rows in view:

- **Labels from `phy`**: the counts are the groups phy itself shows when it opens the folder (the
  `group` column that phy writes at every save). *Unclassified* is the clusters with no group.
- **Labels from `sorter (KSLabel)`**: nobody has saved in phy yet, so the numbers are the sorter's
  own labels. Each number is shown as `23 (sorter)`. They are not a curation: when you open such a
  sort, phy shows every cluster as unsorted.
- **Labels from `none`**: the folder has no label file. Every cluster is unclassified.

A value that could not be read is shown as `not known:` with the reason, never as a number. The
usual reasons are a storage root that is not mapped on this computer and a folder that is not
there (a share that is not mounted).

*Status* and the unit counts come from different places and can differ for a while: a sort saved
in phy opened the ordinary way shows `phy` labels at once, but is `Curated` only when a record of
the save has reached the database.

## What a save records

When you save in a sort opened from the browser, phy saves exactly as it always does. After the
save has succeeded, and without making you wait, it tells the database:

- that a curation was saved in this sort, when the session started and when it was saved;
- the files the save changed or added, each with its size and SHA-256, and for a changed file the
  version it replaces. Files phy did not touch, the raw recording among them, are never read;
- the tag `stage:curated` on the sort's `params.py`.

The save is named after the line phy appends to `phy_curation_history.jsonl`, so that the lab's
pipeline, which also records a phy save when it next looks at the folder, and phy do not make two
records of one save: the database keeps one.

A save that comes while the files of the one before are still being read stops the reading: it
waits only for the piece of a file being read, and the two saves are one record, of the later one.
The curation journal, which grows while you work, is recorded with the bytes it had when it was
read.

Several saves made in quick succession, before the first one's files were read, are one record, of
the last save.

Nothing is recorded:

- for a dataset opened with `phy template-gui`, or in any other way than the browser;
- when the save changed no file.

## Saves that could not be sent

A save never fails and never waits because of the database. When the database cannot be reached,
the record is kept on this computer, in `~/.phy/labdb/pending`, and sent later: when the browser
next reads its rows, before a later save is sent, or with

```bash
phy db-send
```

which prints one line per save. Waiting saves are sent oldest first.

When a saved file cannot be read (another program holds it, or a share dropped), phy tries again
a few times and then keeps the save in the same folder. It is read and sent later, provided the
files are still as the save left them; otherwise it stays there, marked as refused.

A record the database refuses stays in that folder with the database's reason. It is not changed,
not dropped and not sent again by itself; `phy db-browse` and `phy db-send` say that it is there.
After the cause is dealt with, `phy db-send --retry-failed` sends it again.

One limit to know: a waiting record describes the files as they were when it was captured. If
another record of later work on the same files reaches the database first, phy does not send the
earlier one over it. It stays in the folder, marked as refused, for a person to decide.
