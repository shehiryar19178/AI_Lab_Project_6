import csv
import io
import json
import random
import time
import webbrowser
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Timer


class ExamSchedulerGA:
    def __init__(self, courses, rooms, slots, pop_size=60, generations=150, mutation_rate=0.12):
        self.courses = courses
        self.rooms = rooms
        self.slots = slots
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate

    def random_chromosome(self, rng):
        # Each gene: (slot_idx, room_idx) for each course
        return [(rng.randrange(len(self.slots)), rng.randrange(len(self.rooms))) for _ in self.courses]

    def evaluate(self, chrom):
        student_clashes = 0
        room_clashes = 0
        cap_violations = 0
        faculty_clashes = 0

        slot_rooms = defaultdict(list)
        slot_groups = defaultdict(list)
        slot_faculty = defaultdict(list)

        for idx, (s_idx, r_idx) in enumerate(chrom):
            c = self.courses[idx]
            r = self.rooms[r_idx]

            # 1. Room capacity check
            if c["students"] > r["capacity"]:
                cap_violations += 1

            # 2. Same room booked at the same time slot
            if r_idx in slot_rooms[s_idx]:
                room_clashes += 1
            slot_rooms[s_idx].append(r_idx)

            # 3. Same student batch/group having two exams in the same slot
            for grp in c["groups"]:
                if grp in slot_groups[s_idx]:
                    student_clashes += 1
                slot_groups[s_idx].append(grp)

            # 4. Same invigilator/faculty assigned to two rooms at the same time
            if c["faculty"] in slot_faculty[s_idx]:
                faculty_clashes += 1
            slot_faculty[s_idx].append(c["faculty"])

        total_conflicts = student_clashes + room_clashes + cap_violations + faculty_clashes
        penalty = (student_clashes * 12) + (room_clashes * 10) + (cap_violations * 8) + (faculty_clashes * 6)
        fitness = round(1000.0 / (1.0 + penalty), 2)
        return {
            "fitness": fitness,
            "total_conflicts": total_conflicts,
            "student_clashes": student_clashes,
            "room_clashes": room_clashes,
            "cap_violations": cap_violations,
            "faculty_clashes": faculty_clashes,
        }

    def crossover(self, p1, p2, rng):
        if len(p1) < 2:
            return list(p1)
        pt = rng.randint(1, len(p1) - 1)
        return p1[:pt] + p2[pt:]

    def mutate(self, chrom, rng):
        for i in range(len(chrom)):
            if rng.random() < self.mutation_rate:
                if rng.random() < 0.5:
                    chrom[i] = (rng.randrange(len(self.slots)), chrom[i][1])
                else:
                    chrom[i] = (chrom[i][0], rng.randrange(len(self.rooms)))
        return chrom

    def solve(self, seed=42):
        rng = random.Random(seed)
        t0 = time.perf_counter()

        # Baseline: Naive Random Assignment (before GA evolution)
        naive_chrom = self.random_chromosome(rng)
        naive_eval = self.evaluate(naive_chrom)

        population = [self.random_chromosome(rng) for _ in range(self.pop_size)]
        history = []
        best_chrom = None
        best_eval = None
        solved_gen = self.generations

        for gen in range(1, self.generations + 1):
            scored = [(self.evaluate(ch), ch) for ch in population]
            scored.sort(key=lambda x: x[0]["fitness"], reverse=True)

            if best_eval is None or scored[0][0]["fitness"] > best_eval["fitness"]:
                best_eval = scored[0][0]
                best_chrom = list(scored[0][1])

            if gen == 1 or gen % 15 == 0 or best_eval["total_conflicts"] == 0:
                history.append({
                    "gen": gen,
                    "fitness": best_eval["fitness"],
                    "conflicts": best_eval["total_conflicts"],
                })

            if best_eval["total_conflicts"] == 0:
                solved_gen = gen
                break

            # Elitism: carry top 15% directly
            elite_count = max(2, self.pop_size // 6)
            next_pop = [list(ch) for _, ch in scored[:elite_count]]

            # Tournament selection + crossover + mutation
            while len(next_pop) < self.pop_size:
                t1 = max(rng.sample(scored, 4), key=lambda x: x[0]["fitness"])[1]
                t2 = max(rng.sample(scored, 4), key=lambda x: x[0]["fitness"])[1]
                child = self.crossover(t1, t2, rng)
                child = self.mutate(child, rng)
                next_pop.append(child)

            population = next_pop

        dt = (time.perf_counter() - t0) * 1000.0

        timetable = []
        for idx, (s_idx, r_idx) in enumerate(best_chrom):
            c = self.courses[idx]
            r = self.rooms[r_idx]
            s = self.slots[s_idx]
            timetable.append({
                "slot_idx": s_idx,
                "slot": s,
                "code": c["code"],
                "title": c["title"],
                "groups": ", ".join(c["groups"]),
                "students": c["students"],
                "room": r["name"],
                "capacity": r["capacity"],
                "faculty": c["faculty"],
                "status": "OK" if c["students"] <= r["capacity"] else "Over Capacity",
            })

        timetable.sort(key=lambda x: (x["slot_idx"], x["room"]))

        return {
            "naive": naive_eval,
            "best": best_eval,
            "generations_run": solved_gen,
            "runtime_ms": round(dt, 2),
            "history": history,
            "timetable": timetable,
        }


PRESETS = {
    "standard": {
        "name": "CS Department Mid-Term Exam Schedule (14 Courses, 4 Rooms, 6 Time Slots)",
        "rooms": [
            {"name": "Main Auditorium", "capacity": 120},
            {"name": "Block-A Hall 101", "capacity": 70},
            {"name": "Block-B Room 204", "capacity": 50},
            {"name": "CS Lab-3", "capacity": 40},
        ],
        "slots": [
            "Mon 09:00 AM - 12:00 PM",
            "Mon 02:00 PM - 05:00 PM",
            "Tue 09:00 AM - 12:00 PM",
            "Tue 02:00 PM - 05:00 PM",
            "Wed 09:00 AM - 12:00 PM",
            "Wed 02:00 PM - 05:00 PM",
        ],
        "courses": [
            {"code": "CS-301", "title": "Artificial Intelligence", "groups": ["BSCS-5A", "BSCS-5B"], "students": 105, "faculty": "Sir Yaseen"},
            {"code": "CS-305", "title": "Operating Systems", "groups": ["BSCS-5A"], "students": 55, "faculty": "Dr. Kamran"},
            {"code": "CS-309", "title": "Database Systems", "groups": ["BSCS-5B"], "students": 50, "faculty": "Ms. Ayesha"},
            {"code": "CS-201", "title": "Data Structures", "groups": ["BSCS-3A", "BSCS-3B"], "students": 110, "faculty": "Dr. Tariq"},
            {"code": "CS-204", "title": "Discrete Mathematics", "groups": ["BSCS-3A"], "students": 58, "faculty": "Mr. Bilal"},
            {"code": "CS-208", "title": "Computer Architecture", "groups": ["BSCS-3B"], "students": 52, "faculty": "Dr. Kamran"},
            {"code": "CS-401", "title": "Machine Learning", "groups": ["BSCS-7A"], "students": 45, "faculty": "Sir Yaseen"},
            {"code": "CS-405", "title": "Information Security", "groups": ["BSCS-7A", "BSAI-7A"], "students": 85, "faculty": "Dr. Usman"},
            {"code": "AI-302", "title": "Neural Networks", "groups": ["BSAI-5A"], "students": 42, "faculty": "Ms. Sana"},
            {"code": "AI-201", "title": "Probability & Statistics", "groups": ["BSAI-3A", "BSCS-3A"], "students": 95, "faculty": "Mr. Bilal"},
            {"code": "SE-301", "title": "Software Engineering", "groups": ["BSSE-5A"], "students": 48, "faculty": "Ms. Ayesha"},
            {"code": "CS-101", "title": "Programming Fundamentals", "groups": ["BSCS-1A", "BSAI-1A"], "students": 115, "faculty": "Dr. Tariq"},
            {"code": "CS-104", "title": "Calculus & Analytical Geo", "groups": ["BSCS-1A"], "students": 60, "faculty": "Mr. Hamza"},
            {"code": "AI-401", "title": "Natural Language Processing", "groups": ["BSAI-7A"], "students": 36, "faculty": "Ms. Sana"},
        ],
    },
    "heavy": {
        "name": "University Final Exam Week (20 Courses, 5 Rooms, 8 Time Slots)",
        "rooms": [
            {"name": "Convocation Hall", "capacity": 150},
            {"name": "Exam Hall A", "capacity": 90},
            {"name": "Exam Hall B", "capacity": 75},
            {"name": "Seminar Room 1", "capacity": 50},
            {"name": "Computing Lab 2", "capacity": 40},
        ],
        "slots": [
            "Day 1 Morning (09:00 AM)",
            "Day 1 Evening (02:00 PM)",
            "Day 2 Morning (09:00 AM)",
            "Day 2 Evening (02:00 PM)",
            "Day 3 Morning (09:00 AM)",
            "Day 3 Evening (02:00 PM)",
            "Day 4 Morning (09:00 AM)",
            "Day 4 Evening (02:00 PM)",
        ],
        "courses": [
            {"code": "CS-101", "title": "Programming Fundamentals", "groups": ["CS-1A", "CS-1B"], "students": 130, "faculty": "Dr. Tariq"},
            {"code": "CS-102", "title": "ICT & Computing", "groups": ["CS-1A"], "students": 65, "faculty": "Ms. Hina"},
            {"code": "MT-101", "title": "Calculus I", "groups": ["CS-1B", "AI-1A"], "students": 120, "faculty": "Mr. Hamza"},
            {"code": "CS-201", "title": "Data Structures", "groups": ["CS-3A", "CS-3B"], "students": 115, "faculty": "Dr. Tariq"},
            {"code": "CS-202", "title": "Digital Logic Design", "groups": ["CS-3A"], "students": 58, "faculty": "Engr. Saad"},
            {"code": "CS-205", "title": "Object Oriented Prog", "groups": ["CS-3B", "AI-3A"], "students": 105, "faculty": "Ms. Ayesha"},
            {"code": "CS-301", "title": "Artificial Intelligence", "groups": ["CS-5A", "CS-5B"], "students": 110, "faculty": "Sir Yaseen"},
            {"code": "CS-303", "title": "Computer Networks", "groups": ["CS-5A"], "students": 55, "faculty": "Dr. Usman"},
            {"code": "CS-307", "title": "Design & Analysis of Algo", "groups": ["CS-5B"], "students": 55, "faculty": "Dr. Kamran"},
            {"code": "AI-301", "title": "Machine Learning", "groups": ["AI-5A", "CS-7A"], "students": 88, "faculty": "Sir Yaseen"},
            {"code": "AI-304", "title": "Deep Learning", "groups": ["AI-5A"], "students": 44, "faculty": "Ms. Sana"},
            {"code": "CS-402", "title": "Compiler Construction", "groups": ["CS-7A"], "students": 46, "faculty": "Dr. Kamran"},
            {"code": "CS-406", "title": "Cloud Computing", "groups": ["CS-7B"], "students": 48, "faculty": "Dr. Usman"},
            {"code": "SE-302", "title": "Software Quality Eng", "groups": ["SE-5A"], "students": 42, "faculty": "Ms. Ayesha"},
            {"code": "SE-401", "title": "Project Management", "groups": ["SE-7A", "CS-7B"], "students": 82, "faculty": "Mr. Bilal"},
            {"code": "AI-102", "title": "Linear Algebra", "groups": ["AI-1A"], "students": 60, "faculty": "Mr. Hamza"},
            {"code": "AI-204", "title": "Knowledge Representation", "groups": ["AI-3A"], "students": 49, "faculty": "Ms. Sana"},
            {"code": "SE-201", "title": "Requirement Engineering", "groups": ["SE-3A"], "students": 45, "faculty": "Ms. Hina"},
            {"code": "SE-204", "title": "Human Computer Interaction", "groups": ["SE-3A", "CS-5A"], "students": 85, "faculty": "Engr. Saad"},
            {"code": "CS-409", "title": "Parallel & Distributed Sys", "groups": ["CS-7A"], "students": 38, "faculty": "Mr. Bilal"},
        ],
    },
}

LATEST_TIMETABLE = []

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Lab Project #6 — University Exam Scheduling with Genetic Algorithm</title>
<style>
  :root {
    --bg: #f1f5f9; --card: #ffffff; --border: #cbd5e1; --text: #0f172a;
    --muted: #475569; --teal: #0d9488; --navy: #1e3a8a; --amber: #d97706; --red: #dc2626; --green: #16a34a;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  .banner { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 18px 28px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  .banner h1 { margin: 0; font-size: 1.38rem; }
  .banner p { margin: 4px 0 0 0; font-size: 0.86rem; color: #cbd5e1; }
  .container { max-width: 1260px; margin: 20px auto; padding: 0 20px; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
  @media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
  .kpi { background: var(--card); border: 1px solid var(--border); border-top: 4px solid var(--teal); border-radius: 10px; padding: 14px 16px; }
  .kpi-t { font-size: 0.78rem; text-transform: uppercase; font-weight: 700; color: var(--muted); }
  .kpi-v { font-size: 1.45rem; font-weight: 800; margin-top: 4px; }
  .kpi-s { font-size: 0.8rem; color: var(--teal); font-weight: 600; margin-top: 2px; }
  .controls-bar { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; margin-bottom: 20px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between; }
  .ctrl-group { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  label { font-size: 0.82rem; font-weight: 600; color: var(--muted); display: flex; flex-direction: column; gap: 3px; }
  select, input { padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 0.88rem; background: #f8fafc; }
  button { background: var(--teal); color: #fff; border: none; border-radius: 6px; padding: 9px 15px; font-weight: 600; cursor: pointer; font-size: 0.88rem; }
  button.navy { background: var(--navy); }
  button.outline { background: #fff; color: var(--text); border: 1px solid var(--border); }
  .grid { display: grid; grid-template-columns: 1fr 1.35fr; gap: 20px; margin-bottom: 20px; }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  .card h2 { margin: 0 0 12px 0; font-size: 1.05rem; color: var(--navy); border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th { background: #f1f5f9; text-align: left; padding: 9px 10px; color: var(--muted); border-bottom: 2px solid var(--border); }
  td { padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }
  .badge { padding: 2px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; }
  .b-ok { background: #dcfce7; color: #166534; }
  .b-err { background: #fee2e2; color: #991b1b; }
  .bar-wrap { background: #e2e8f0; height: 10px; border-radius: 5px; overflow: hidden; margin-top: 4px; }
  .bar-fill { height: 100%; background: var(--teal); }
</style>
</head>
<body>
  <div class="banner">
    <div>
      <h1>University Exam Timetable Scheduler — Genetic Algorithm Optimizer</h1>
      <p>AI Lab Project #6 | Automated Clash-Free Date-Sheet Generation Under Student, Room Capacity & Faculty Constraints</p>
    </div>
    <button class="outline" style="color:#0f172a;" onclick="window.location.href='/export_csv'">Download Date-Sheet (CSV)</button>
  </div>

  <div class="container">
    <div class="kpis">
      <div class="kpi"><div class="kpi-t">Schedule Conflicts</div><div class="kpi-v" id="kpiConflicts">--</div><div class="kpi-s" id="kpiStatus">Hard Constraints</div></div>
      <div class="kpi" style="border-top-color:var(--navy);"><div class="kpi-t">Fitness Score</div><div class="kpi-v" id="kpiFitness">--</div><div class="kpi-s">Max Possible: 1000</div></div>
      <div class="kpi" style="border-top-color:var(--amber);"><div class="kpi-t">Generations Needed</div><div class="kpi-v" id="kpiGens">--</div><div class="kpi-s" id="kpiTime">Execution Time</div></div>
      <div class="kpi" style="border-top-color:var(--red);"><div class="kpi-t">Random Baseline Clashes</div><div class="kpi-v" id="kpiNaive">--</div><div class="kpi-s">Before GA Evolution</div></div>
    </div>

    <div class="controls-bar">
      <div class="ctrl-group">
        <label>Exam Dataset Scenario
          <select id="preset">
            <option value="standard">CS Department Mid-Terms (14 Courses, 4 Rooms, 6 Slots)</option>
            <option value="heavy">University Final Week (20 Courses, 5 Rooms, 8 Slots)</option>
          </select>
        </label>
        <label>Population Size
          <input type="number" id="popSize" value="60" min="20" max="200" style="width:90px;">
        </label>
        <label>Max Generations
          <input type="number" id="maxGens" value="150" min="30" max="500" style="width:95px;">
        </label>
        <label>Mutation Rate
          <input type="number" id="mutRate" value="0.12" step="0.02" min="0.02" max="0.5" style="width:85px;">
        </label>
      </div>
      <button class="navy" onclick="runGA()">Generate Clash-Free Date-Sheet</button>
    </div>

    <div class="grid">
      <div class="card">
        <h2>1. Constraint Satisfaction Comparison (Before vs. After GA)</h2>
        <table>
          <thead><tr><th>Constraint Type</th><th>Random Schedule</th><th>Genetic Algorithm</th></tr></thead>
          <tbody id="constraintBody"></tbody>
        </table>

        <h3 style="font-size:0.92rem; color:var(--navy); margin-top:16px; margin-bottom:6px;">Evolution Progress (Fitness Convergence)</h3>
        <div id="historyBox" style="font-size:0.82rem;"></div>
      </div>

      <div class="card">
        <h2>2. Generated Clash-Free University Exam Date-Sheet</h2>
        <div style="max-height: 440px; overflow-y: auto;">
          <table>
            <thead>
              <tr>
                <th>Exam Day & Time Slot</th>
                <th>Course</th>
                <th>Student Batches</th>
                <th>Assigned Room</th>
                <th>Students / Cap</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody id="timetableBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

<script>
async function runGA() {
  const payload = {
    preset: document.getElementById('preset').value,
    pop_size: parseInt(document.getElementById('popSize').value) || 60,
    generations: parseInt(document.getElementById('maxGens').value) || 150,
    mutation_rate: parseFloat(document.getElementById('mutRate').value) || 0.12
  };
  const res = await fetch('/schedule', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const d = await res.json();

  document.getElementById('kpiConflicts').textContent = d.best.total_conflicts + ' Clashes';
  document.getElementById('kpiStatus').textContent = d.best.total_conflicts === 0 ? '100% Clash-Free Validated' : 'Near-Optimal Schedule';
  document.getElementById('kpiFitness').textContent = d.best.fitness + ' / 1000';
  document.getElementById('kpiGens').textContent = 'Gen #' + d.generations_run;
  document.getElementById('kpiTime').textContent = 'Solved in ' + d.runtime_ms + ' ms';
  document.getElementById('kpiNaive').textContent = d.naive.total_conflicts + ' Clashes';

  const rows = [
    ['Student Batch Double-Booking', d.naive.student_clashes, d.best.student_clashes],
    ['Same Room Double-Booking', d.naive.room_clashes, d.best.room_clashes],
    ['Room Seating Capacity Exceeded', d.naive.cap_violations, d.best.cap_violations],
    ['Faculty Invigilator Clash', d.naive.faculty_clashes, d.best.faculty_clashes],
    ['Total Hard Violations', d.naive.total_conflicts, d.best.total_conflicts]
  ];
  document.getElementById('constraintBody').innerHTML = rows.map(r => `
    <tr>
      <td><b>${r[0]}</b></td>
      <td><span class="badge b-err">${r[1]} clashes</span></td>
      <td><span class="badge ${r[2] === 0 ? 'b-ok' : 'b-err'}">${r[2]} clashes</span></td>
    </tr>
  `).join('');

  document.getElementById('historyBox').innerHTML = d.history.map(h => `
    <div style="margin-bottom:6px;">
      <div style="display:flex; justify-content:space-between;">
        <span>Generation ${h.gen}</span>
        <span>Fitness: <b>${h.fitness}</b> (${h.conflicts} conflicts)</span>
      </div>
      <div class="bar-wrap"><div class="bar-fill" style="width:${(h.fitness/1000)*100}%;"></div></div>
    </div>
  `).join('');

  document.getElementById('timetableBody').innerHTML = d.timetable.map(t => `
    <tr>
      <td><b>${t.slot}</b></td>
      <td><b>${t.code}</b> — ${t.title}</td>
      <td>${t.groups}</td>
      <td>${t.room}</td>
      <td>${t.students} / ${t.capacity}</td>
      <td><span class="badge ${t.status === 'OK' ? 'b-ok' : 'b-err'}">${t.status}</span></td>
    </tr>
  `).join('');
}

runGA();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/export_csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["Time Slot", "Course Code", "Course Title", "Student Batches", "Assigned Room", "Students", "Room Capacity", "Faculty", "Status"])
            for row in LATEST_TIMETABLE:
                writer.writerow([row["slot"], row["code"], row["title"], row["groups"], row["room"], row["students"], row["capacity"], row["faculty"], row["status"]])
            data = buf.getvalue().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Disposition", "attachment; filename=AI_Lab_Project06_Exam_DateSheet.csv")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        global LATEST_TIMETABLE
        if self.path == "/schedule":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            p = PRESETS.get(payload.get("preset", "standard"), PRESETS["standard"])
            ga = ExamSchedulerGA(
                p["courses"],
                p["rooms"],
                p["slots"],
                pop_size=payload.get("pop_size", 60),
                generations=payload.get("generations", 150),
                mutation_rate=payload.get("mutation_rate", 0.12),
            )
            res = ga.solve()
            LATEST_TIMETABLE = res["timetable"]
            self._send_json(res)


if __name__ == "__main__":
    PORT = 8097
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Exam Scheduling GA Dashboard running at http://127.0.0.1:{PORT}")
    Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
