"""Read-only, post-run observers. No result flows back to a controller."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np


def reconcile(db, m, spec):
    """Reconstruct *individual* balances from typed events, independently of native counters."""
    initial = m["initial_ledger"]
    ledger = m["ledger"]
    current = {int(b[0]): np.array(b[4:6]) for b in m["initial"]}
    supply = {
        int(site["id"]): np.array(q)
        for site, q in zip(spec["world"]["feeders"], initial["stocks"], strict=True)
    }
    totals = {k: np.array(initial[k]) for k in ("stored", "consumed", "added", "lost")}
    deposited, erased = initial["deposited"], initial["erased"]
    residuals = []
    rows = db.sql("""select type, worker, other, fsum(volume), fsum(sugar), fsum(signal)
                 from events group by all order by type, worker, other""").fetchall()
    for kind, worker, other, v, s, mass in rows:
        q = np.array([v, s])
        if kind == "drink":
            supply[other] -= q
            current[worker] += q
        elif kind == "store":
            current[worker] -= q
            totals["stored"] += q
        elif kind == "transfer":
            if worker == other:
                raise ValueError("Self-transfer in event ledger")
            current[worker] -= q
            current[other] += q
        elif kind in ("refill", "replace", "supply"):
            supply[other] += q
            totals["added"] += q
        elif kind == "consume":
            totals["stored"] -= q
            totals["consumed"] += q
        elif kind == "discard":
            supply[other] -= q
            totals["lost"] += q
        elif kind in ("stroke", "deposit"):
            deposited += mass
        elif kind == "erase":
            erased += mass
        elif v or s or mass:
            raise ValueError("Unidentified material flux")

    def check(observed, expected):
        discrepancy = float(np.max(np.abs(np.asarray(observed) - np.asarray(expected))))
        if not np.allclose(observed, expected, rtol=1e-8, atol=1e-9):
            raise ValueError(f"Unexplained material balance error of {discrepancy}")
        residuals.append(discrepancy)

    for row in m["final"]:
        check(current[int(row[0])], row[4:6])
    for src, stock in zip(spec["world"]["feeders"], ledger["stocks"], strict=True):
        check(supply[int(src["id"])], stock)
    for k, v in totals.items():
        check(v, ledger[k])
    check(deposited, ledger["deposited"])
    check(erased, ledger["erased"])
    check(
        np.add(ledger["initial"], ledger["added"]),
        np.sum([ledger[k] for k in ("stored", "consumed", "lost", "sources", "crops")], axis=0),
    )
    check(ledger["background"] + deposited, ledger["signal"] + ledger["evaporated"] + erased)
    # Check that every accepted transaction has at most one partner that tick.
    conflict = db.sql("""
      select count(*) from (
        select tick,worker from (
          select tick,worker from events where type in ('drink','store','transfer')
          union all select tick,other from events where type='transfer'
        ) group by tick,worker having count(*)>1
      )
    """).fetchall()[0][0]
    if conflict:
        raise ValueError("Multiple same-tick resource transactions")
    invalid = db.sql("""select count(*) from events
                      where volume<0 or sugar<0 or signal<0 or not isfinite(volume+sugar+signal)""").fetchall()[
        0
    ][0]
    if invalid:
        raise ValueError("Invalid resource amount")
    return {
        "max_abs_error": max(residuals),
        "individual_checks": len(residuals),
        "double_claims": conflict,
        "balanced": True,
    }


def gini(values):
    values = np.sort(np.array(values, dtype=float))
    if not values.size or not values.sum():
        return None
    n = len(values)
    return float((2 * np.arange(1, n + 1) - n - 1) @ values / (n * values.sum()))


def summarize(path, m, spec):
    """Compute estimates from sampled frames and exact event totals with distinct denominators."""
    path = Path(path)
    dt = m["dt"]
    n = len(m["initial"])
    duration = (m["stop"] - m["start"]) * dt
    report = {"duration_s": duration, "population": n, "event_count": m["event_count"]}
    with duckdb.connect(config={"threads": 1}) as db:
        db.read_parquet(str(path / "frames.parquet")).create_view("frames")
        db.read_parquet(str(path / "events.parquet")).create_view("events")
        count, unique = db.sql("select count(*),count(distinct event_id) from events").fetchall()[0]
        if count != m["event_count"] or unique != count:
            raise ValueError("Event ID mismatch")
        report["accounting"] = reconcile(db, m, spec)
        report["events"] = dict(
            db.sql("select type,count(*) from events group by type order by type").fetchall()
        )
        # Retrospective classifications. A loaded movement is a candidate return
        # only if its range to the nest is decreasing. No global range goes into sense().
        nest = spec["world"]["nest"]
        db.execute(
            """create temp table states as with distances as (
                    select tick,worker,volume,exchange,intake,waiting,speed,trail_l,trail_r,
                        sqrt((x-?)^2+(y-?)^2) as d from frames
                    ), paired as (
                    select *,tick-lag(tick,1,?) over w as span,lag(d) over w as prev
                    from distances window w as (partition by worker order by tick))
                    select tick,worker,span,
                    case when abs(exchange)>0 then 'transfer'
                         when intake>0 then 'feeding'
                         when waiting>0 then 'queue'
                         when speed<2 then 'inactive'
                         when ? > 0 and volume>0 and d<prev then 'loaded_approach'
                         when trail_l+trail_r>0.01 then 'trail_exposed'
                         else 'other_travel' end as activity from paired""",
            [nest["x"], nest["y"], m["start"], nest["radius"]],
        )
        report["sampled_worker_seconds"] = {
            k: dt * int(v)
            for k, v in db.sql(
                "select activity,sum(span) from states group by activity order by activity"
            ).fetchall()
        }
        report["unsampled_worker_seconds"] = max(
            0.0, duration * n - sum(report["sampled_worker_seconds"].values())
        )
        report["samples"] = db.sql("select count(*) from frames").fetchall()[0][0]
        report["encounters"] = dict(
            zip(
                ("contact_ticks", "bouts"),
                db.sql("""
             with c as (select tick-lag(tick) over (partition by worker,other order by tick) as gap
                     from events where type='contact')
             select count(*),count(*) filter (where gap is null or gap>1) from c
             """).fetchall()[0],
                strict=True,
            )
        )
        report["sources"] = []
        for site in spec["world"]["feeders"]:
            index = site["id"]
            r = db.execute(
                """with q as (
                  select *,lag(tick) over (partition by worker order by tick) as previous
                  from events where type='drink' and other=?
                )
                select min(tick),count(distinct worker),count(*),
                    count(*) filter(where previous is null or previous+1<tick),
                    coalesce(fsum(volume),0),coalesce(fsum(sugar),0)
                from q""",
                [index],
            ).fetchall()[0]
            first = db.execute(
                "select min(tick) from events where type='arrival' and other=?", [index]
            ).fetchall()[0][0]
            max_queue = db.execute(
                """select coalesce(max(q),0) from (
                     select tick,count(*) q from events where type='queue' and other=? group by tick)""",
                [index],
            ).fetchall()[0][0]
            report["sources"].append(
                dict(
                    id=index,
                    first_contact_tick=first,
                    first_intake_tick=r[0],
                    drinkers=r[1],
                    intake_worker_ticks=r[2],
                    bouts=r[3],
                    volume_ul=r[4],
                    sugar_umol=r[5],
                    peak_queue=max_queue,
                )
            )
        workers = {
            int(p[0]): dict(
                id=int(p[0]),
                drinking_ticks=0,
                delivered_umol=0.0,
                arrivals=0,
                source_changes=0,
                first_store_tick=None,
            )
            for p in m["initial"]
        }
        for who, ticks, amount, first, count in db.sql("""
           select worker,count(*) filter(where type='drink'),coalesce(fsum(sugar) filter(where type='store'),0),
             min(tick) filter(where type='store'),count(*) filter(where type='arrival')
             from events where worker>=0 group by worker order by worker""").fetchall():
            workers[who].update(
                drinking_ticks=ticks, delivered_umol=amount, first_store_tick=first, arrivals=count
            )
        for who, changes in db.sql("""select worker,count(*) from
             (select worker,other,lag(other) over (partition by worker order by tick) previous
              from events where type='drink') where other!=previous group by worker""").fetchall():
            workers[who]["source_changes"] = changes
        report["workers"] = list(workers.values())
        report["drinking_gini"] = gini([w["drinking_ticks"] for w in workers.values()])
        sugar = sum(w["delivered_umol"] for w in workers.values())
        report["delivered_umol"] = sugar
        report["umol_per_worker_hour"] = sugar * 3600 / (n * duration)
        # One trip here spans first intake to first store after intake. Group
        # long unloading bouts to avoid counting repeated ticks as trips.
        trip_data = db.sql("""with changes as (
                 select tick,worker,type, lag(type) over(partition by worker order by tick) as prev
                 from events where type in ('drink','store')
            ), starts as (
                 select tick,worker,type,lag(tick) over(partition by worker order by tick) as previous
                 from changes where type is distinct from prev
            )
            select worker,previous,tick from starts
            where type='store' and previous is not null order by tick,worker""").fetchall()
        report["intake_to_store_ticks"] = trip_data
        report["intake_to_store_median_s"] = (
            float(np.median([r[2] - r[1] for r in trip_data]) * dt) if trip_data else None
        )
        report["first_new_drinker_lag_s"] = None
        first_two = db.sql(
            "select min(tick) t from events where type='drink' group by worker order by t limit 2"
        ).fetchall()
        if len(first_two) == 2:
            report["first_new_drinker_lag_s"] = (first_two[1][0] - first_two[0][0]) * dt
        report["notes"] = (
            "Activity times are sampled estimates. First-to-second drinker lag is descriptive. Causal recruitment is untested."
        )
    return report
