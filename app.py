import os
import re
import sqlite3
import torch
import torch.nn.functional as F

from flask import Flask, render_template, request, redirect, session
from torchvision import transforms, models
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "breast_cancer_ai"

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cpu")

# -----------------------
# DATABASE
# -----------------------

def create_db():

    os.makedirs("database", exist_ok=True)

    conn = sqlite3.connect("database/users.db", timeout=10)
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

# -----------------------
# MODELS
# -----------------------

binary_classes = ["Benign","Malignant"]

multiclass_classes = [
"Adenosis",
"Ductal Carcinoma",
"Fibroadenoma",
"Lobular Carcinoma",
"Mucinous Carcinoma",
"Papillary Carcinoma",
"Phyllodes Tumor",
"Tubular Adenoma"
]

binary_model = models.resnet18(weights=None)
binary_model.fc = torch.nn.Linear(binary_model.fc.in_features,2)
binary_model.load_state_dict(torch.load("models/binary_model.pth",map_location=device))
binary_model.eval()

multiclass_model = models.resnet18(weights=None)
multiclass_model.fc = torch.nn.Linear(multiclass_model.fc.in_features,8)
multiclass_model.load_state_dict(torch.load("models/multiclass_model.pth",map_location=device))
multiclass_model.eval()

# -----------------------
# IMAGE TRANSFORM
# -----------------------

transform = transforms.Compose([
transforms.Resize((224,224)),
transforms.ToTensor()
])

# -----------------------
# LOGIN
# -----------------------

@app.route("/",methods=["GET","POST"])
def login():

    if request.method=="POST":

        username=request.form["username"]
        password=request.form["password"]

        conn=sqlite3.connect("database/users.db",timeout=10)
        c=conn.cursor()

        c.execute(
        "SELECT * FROM users WHERE username=? AND password=?",
        (username,password)
        )

        user=c.fetchone()
        conn.close()

        if user:
            session["user"]=username
            return redirect("/dashboard")

        else:
            return render_template("login.html",error="Invalid username or password")

    return render_template("login.html")


# -----------------------
# SIGNUP
# -----------------------

@app.route("/signup",methods=["GET","POST"])
def signup():

    if request.method=="POST":

        username=request.form["username"]
        email=request.form["email"]
        password=request.form["password"]

        pattern=r'^[a-zA-Z0-9._%+-]+@gmail\.com$'

        if not re.match(pattern,email):
            return "Invalid Email Address (Use Gmail)"

        conn=sqlite3.connect("database/users.db",timeout=10)
        c=conn.cursor()

        c.execute(
        "INSERT INTO users(username,email,password) VALUES (?,?,?)",
        (username,email,password)
        )

        conn.commit()
        conn.close()

        return redirect("/")

    return render_template("signup.html")


# -----------------------
# DASHBOARD
# -----------------------

@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect("/")

    return render_template("dashboard.html")


# -----------------------
# DETECTION PAGE
# -----------------------

@app.route("/home")
def home():

    if "user" not in session:
        return redirect("/")

    return render_template("index.html")


# -----------------------
# SUMMARY PAGE
# -----------------------

@app.route("/summary")
def summary():

    if "user" not in session:
        return redirect("/")

    return render_template("summary.html")


# -----------------------
# PREDICTION
# -----------------------

@app.route("/predict",methods=["POST"])
def predict():

    if "user" not in session:
        return redirect("/")

    file=request.files["image"]

    filename=secure_filename(file.filename)
    filepath=os.path.join(UPLOAD_FOLDER,filename)

    file.save(filepath)

    img=Image.open(filepath).convert("RGB")
    img=transform(img).unsqueeze(0)

    with torch.no_grad():

        output1=binary_model(img)
        prob1=F.softmax(output1,dim=1)
        conf1,pred1=torch.max(prob1,1)

        binary_result=binary_classes[pred1.item()]

        output2=multiclass_model(img)
        prob2=F.softmax(output2,dim=1)
        conf2,pred2=torch.max(prob2,1)

        cancer_type=multiclass_classes[pred2.item()]
        probability=round(conf2.item()*100,2)

    session["image"]=filepath
    session["binary"]=binary_result
    session["cancer"]=cancer_type
    session["prob"]=probability

    return redirect("/result")


# -----------------------
# RESULT
# -----------------------

@app.route("/result")
def result():

    if "image" not in session:
        return redirect("/home")

    image=session.pop("image")
    binary=session.pop("binary")
    cancer=session.pop("cancer")
    prob=session.pop("prob")

    return render_template(
    "index.html",
    image=image,
    binary=binary,
    cancer=cancer,
    prob=prob
    )


# -----------------------
# LOGOUT
# -----------------------

@app.route("/logout")
def logout():

    session.clear()
    return redirect("/")


# -----------------------

if __name__=="__main__":
    app.run(debug=True)