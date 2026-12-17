"""Builds the in-app Guide (HTML) from the registered plants and algorithms, so it never goes stale."""
from html import escape
from core.optimizer_base import REGISTRY

def guide_html(plant):
    h = ["<h2>How this app works</h2>",
         "<p>You describe a system (a <b>project</b>), the app simulates it in PyBullet, searches for the best controller settings in simulation, "
         "and then writes the Arduino code for you to approve and test on the real robot. If the real robot behaves differently, you correct the "
         "specification and repeat. The default project is a two-wheel self-balancing robot.</p>",
         "<h3>Workflow</h3><ol><li><b>Project</b>: enter your robot's measurements. Better measurements give simulated gains that work on the real robot.</li>"
         "<li><b>Tune</b>: pick an algorithm, a budget (how many simulations it may run) and press Start.</li>"
         "<li><b>Results</b>: compare the tuned gains with your baseline gains, on tests the search never saw.</li>"
         "<li><b>Experiments</b>: repeat with many seeds to find out whether an algorithm, the surrogate or the adaptive operator really helps.</li>"
         "<li><b>Code and approve</b>: generate the Arduino sketch, read the automatic safety checks, approve it yourself, export it, upload it with the Arduino IDE.</li>"
         "<li><b>Real robot</b>: log the serial output, load it here and overlay it on the simulation. If they disagree, update the specification and tune again.</li></ol>",
         "<h3>The objective (what 'good' means)</h3><p>The tuner minimises one number, the <b>cost</b>, averaged over several randomised tests "
         "(different start tilt, push direction and strength, chassis mass, gyro bias, sensor noise). A fall adds a large penalty, bigger the sooner it happens. "
         "The terms and their weights (change them on the Tune tab):</p><ul>"]
    for k, (lab, w, hlp) in plant.cost_terms.items(): h.append(f"<li><b>{escape(lab)}</b> (weight {w}): {escape(hlp)}</li>")
    h += ["</ul><h3>Constraints, budget, stopping and human oversight</h3><ul>"
          "<li><b>Constraints</b>: every gain stays inside the bounds you set; tilting past the safety cut-off counts as a fall; the firmware limits the motor command to &plusmn;255, ramps up slowly and switches off past the cut-off.</li>"
          "<li><b>Budget</b>: the number of real simulations. Every algorithm gets exactly the same budget, so comparisons are fair.</li>"
          "<li><b>Stopping</b>: budget used up, or no improvement for N simulations (patience), or a target cost reached, or you press Stop.</li>"
          "<li><b>Human oversight</b>: nothing is exported until you have read the code and the safety checks and ticked the approval box. Test with the wheels off the ground first.</li></ul>",
          "<h3>The tuned parameters</h3><ul>"]
    for p in plant.params: h.append(f"<li><b>{escape(p.label)}</b> ({escape(p.key)}, {escape(p.unit)}): {escape(p.help)}</li>")
    h.append("</ul><h3>The search algorithms</h3><p>Each one proposes sets of gains; the app simulates them and reports the costs back. "
             "New algorithms are plug-ins: add one file in the <code>algorithms</code> folder.</p><ul>")
    for name, cls in REGISTRY.items():
        h.append(f"<li><b>{escape(name)}</b> &ndash; {escape(cls.summary)}<br>{escape(cls.explanation)}</li>")
    h += ["</ul><h3>The two helpers that make it a hybrid system</h3><ul>"
          "<li><b>Learned surrogate</b>: a Gaussian-process model learns from every simulation so far and predicts the cost of new candidates. "
          "Only the most promising half is simulated for real; the rest are given a pessimistic predicted cost so they cannot win by luck. "
          "Reported results always come from real simulations. It can speed up the search, but with few samples it can also mislead it &ndash; use the Experiments tab to find out.</li>"
          "<li><b>Adaptive operator selection</b>: a bandit (UCB1) tries the algorithm's alternative settings (for example PSO explore/balanced/exploit) and "
          "gives more turns to whichever setting has recently produced improvements.</li></ul>",
          "<h3>The LLM</h3><p>The language model is used for one thing only: writing the hardware-specific part of the Arduino code (IMU, motor driver, encoder pins). "
          "The balancing logic, safety limits and tuned numbers are never written by the model; the app inserts them and verifies by checksum that they are unchanged.</p>",
          "<h3>Reading results honestly</h3><p>Differences smaller than the run-to-run spread are not evidence. The Experiments tab reports an effect size and a permutation-test p-value "
          "against random search, and says 'cannot tell' when the data does not support a claim.</p>"]
    return "".join(h)
