// Workspace sign-in: post the name and password, then go where the visitor was headed.

const form = document.getElementById("signin-form");
const error = document.getElementById("signin-error");
const note = document.getElementById("signin-note");
const card = document.querySelector(".signin-card");
const submit = form.querySelector("button[type=submit]");
const params = new URLSearchParams(location.search);

if (params.get("guest") === "expired") {
  note.textContent = "That access link has expired or was withdrawn. Ask the team for a new one.";
  note.hidden = false;
}
form.username.focus();

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  error.textContent = "";
  const username = form.username.value.trim();
  const password = form.password.value;
  if (!username || !password) {
    error.textContent = "Enter your name and password.";
    return;
  }
  submit.setAttribute("aria-busy", "true");
  submit.textContent = "Signing in…";
  try {
    const res = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ username, password, next: params.get("next") || "/app" }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || "Sign-in failed. Try again.");
    location.replace(body.next || "/app");
  } catch (err) {
    error.textContent = err.message;
    form.password.value = "";
    form.password.focus();
    card.classList.remove("is-shaking");
    void card.offsetWidth;
    card.classList.add("is-shaking");
    submit.removeAttribute("aria-busy");
    submit.textContent = "Sign in";
  }
});
