import os
import re
import sqlite3

from flask import Flask, render_template, request, redirect, session
from werkzeug.utils import secure_filename

from predict import predict_image   # ✅ import your function

app = Flask(__name__)
app.secret_key = "breast_cancer_ai"

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- DATABASE ----------------

def create_db():

    os.makedirs("database", exist_ok=True)

    conn = sqlite3.connect("database/users.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        email TEXT,
        password TEXT
    )
    """)

    conn.commit()
    conn.close()

create_db()

# ---------------- LOGIN ----------------

@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("database/users.db")
        c = conn.cursor()

        c.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        )

        user = c.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect("/dashboard")
        else:
            return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")


# ---------------- SIGNUP ----------------

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        pattern = r'^[a-zA-Z0-9._%+-]+@gmail\.com$'

        if not re.match(pattern, email):
            return "Invalid Email (Use Gmail)"

        conn = sqlite3.connect("database/users.db")
        c = conn.cursor()

        c.execute(
            "INSERT INTO users(username,email,password) VALUES (?,?,?)",
            (username, email, password)
        )

        conn.commit()
        conn.close()

        return redirect("/")

    return render_template("signup.html")


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect("/")

    return render_template("dashboard.html")


# ---------------- HOME ----------------

@app.route("/home")
def home():

    if "user" not in session:
        return redirect("/")

    return render_template("index.html")


# ---------------- SUMMARY ----------------

@app.route("/summary")
def summary():

    if "user" not in session:
        return redirect("/")

    return render_template("summary.html")


# ---------------- PREDICT ----------------

@app.route("/predict", methods=["POST"])
def predict():

    if "user" not in session:
        return redirect("/")

    file = request.files["image"]

    if file.filename == "":
        return redirect("/home")

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    file.save(filepath)

    # 🔥 CALL MODEL
    binary, cancer, prob, g1, g2, g3 = predict_image(filepath)

    # Save in session
    session["image"] = filepath
    session["binary"] = binary
    session["cancer"] = cancer
    session["prob"] = prob
    session["g1"] = g1
    session["g2"] = g2
    session["g3"] = g3

    return redirect("/result")


# ---------------- RESULT ----------------

@app.route("/result")
def result():

    if "image" not in session:
        return redirect("/home")

    image = session.pop("image")
    binary = session.pop("binary")
    cancer = session.pop("cancer")
    prob = session.pop("prob")
    g1 = session.pop("g1")
    g2 = session.pop("g2")
    g3 = session.pop("g3")

    return render_template(
        "index.html",
        image=image,
        binary=binary,
        cancer=cancer,
        prob=prob,
        gradcam1=g1,
        gradcam2=g2,
        gradcam3=g3
    )


# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=True)