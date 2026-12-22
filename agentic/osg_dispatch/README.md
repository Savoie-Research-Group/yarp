# OSG dispatcher

Setup (account, SSH, access point) is in `../README.md`, section 3. Design record: `DESIGN.md`.

| File | Runs on | What it does |
|---|---|---|
| `crc_dispatch.py` | CRC | Serves a YARP hand-off folder (`htcondor_handoff_dir`): uploads task folders, downloads and verifies finished ones, writes the done tickets YARP waits for, keeps `STATUS.md`, `ledger.tsv`, `events.jsonl` |
| `osg_agent.py` | ap40 (copied there by `crc_dispatch.py deploy`) | Submits uploaded jobs with YARP's own HTCondor submit-file writer, watches the queue, raises memory on a memory hold, resubmits once a job removed after a hold, checksums finished jobs, deletes acknowledged ones |

One campaign = one JSON config (the project generator writes one per DFT run, `../project_kit/templates/scripts/dft_01_prepare.sh`):

```json
{
 "name": "khp_dft_pilot",
 "handoff_dir": "/path/to/run/handoff",
 "remote_host": "osg",
 "remote_base": "yarp-explore/dispatch/khp_dft_pilot",
 "local_yarp": "<yarp>",
 "max_outstanding": 50,
 "interval_s": 120,
 "remote_interval_s": 120,
 "agent_limits": {"max_dir_gb": 15, "max_resubmit": 1}
}
```

```bash
python bin/crc_dispatch.py <config.json> deploy         # copy agent, limits and YARP to ap40
python bin/crc_dispatch.py <config.json> start-remote   # tmux "osgd-<name>" on ap40
python bin/crc_dispatch.py <config.json> loop           # run this inside tmux on CRC
python bin/crc_dispatch.py <config.json> status
```

Job states on CRC (`<handoff_dir>/state/<job_id>.json`): `READY` (ticket seen) → `UPLOADED`
(on ap40; the agent reports IDLE / RUNNING / HELD / WAITING / FINISHED) → `RETRIEVED` (verified
copy in the YARP task folder, done ticket written) → `CLEANED` (deleted on ap40).

Storage limits: at most `max_outstanding` jobs on ap40 at once (CRC side), and the agent stops
submitting while the campaign folder is larger than `max_dir_gb`.

Not yet done compared with the plan in `DESIGN.md`: no SQLite ledger (plain files instead), no
`yarpq` command (`status` and `ledger.tsv` instead), no email on link loss, no container pull script.
