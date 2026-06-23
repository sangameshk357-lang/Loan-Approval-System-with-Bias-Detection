import joblib
from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import pandas as pd
import sqlite3

def detect_bias(user_input, prediction):
    bias_flags = []

    if user_input['Property_Area'] == 'Rural' and str(prediction).lower() in ['1']:
        bias_flags.append("Rural applicants may be disadvantaged")

    if user_input['Education'] == 'Not Graduate' and str(prediction).lower() in ['1']:
        bias_flags.append("Education level influenced decision")

    return bias_flags

def generate_reasons(user_input):
    reasons = []

    if float(user_input['ApplicantIncome']) < 2500:
        reasons.append("Low applicant income")

    if int(user_input['Credit_History']) == 0:
        reasons.append("Poor credit history")

    if float(user_input['LoanAmount']) > 500000:
        reasons.append("High loan amount requested")

    if int(user_input['Dependents']) > 3:
        reasons.append("High number of dependents")

    if not reasons:
        reasons.append("All financial indicators look good")

    return reasons

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# =========================
# DATABASE
# =========================

def init_db():

    conn = sqlite3.connect('loan.db')

    conn.execute('''
    CREATE TABLE IF NOT EXISTS applications (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        loan_id TEXT,
        gender TEXT,
        education TEXT,
        income REAL,
        loan_amount REAL,
        status TEXT

    )
    ''')

    conn.close()

init_db()

@app.route('/')
def first_page():
    return redirect(url_for('login'))

# Load files
model = joblib.load('ensemble_model.pkl')
robust_scaler = joblib.load('scaler.pkl')
trained_columns = joblib.load('columns.pkl')

# Input fields
INPUT_FIELDS = [
    "Loan_ID", "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "ApplicantIncome", "CoapplicantIncome",
    "LoanAmount", "Loan_Amount_Term", "Credit_History", "Property_Area"
]

# Home route
@app.route('/home', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            user_input = {}

            for field in INPUT_FIELDS:
                value = request.form.get(field)

                if not value:
                    return render_template(
                        'index.html',
                        error=f"Fill {field}",
                        inputs=request.form
                    )

                # Convert types
                if field in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
                    user_input[field] = float(value)

                elif field in ["Dependents", "Credit_History"]:
                    user_input[field] = int(value)

                else:
                    user_input[field] = value

            # INR values
            user_input['LoanAmount_INR'] = float(user_input['LoanAmount'])
            user_input['ApplicantIncome_INR'] = float(user_input['ApplicantIncome'])
            user_input['CoapplicantIncome_INR'] = float(user_input['CoapplicantIncome'])

            # Convert to DataFrame
            input_df = pd.DataFrame([user_input])

            # One-hot encoding
            input_df = pd.get_dummies(input_df)

            # Match training columns
            input_df = input_df.reindex(columns=trained_columns, fill_value=0)

            # Scale
            input_scaled = robust_scaler.transform(input_df)

           # Predict
            prediction = model.predict(input_scaled)[0]

            # Default confidence
            if hasattr(model, "predict_proba"):
             confidence = max(model.predict_proba(input_scaled)[0])
            else:
              confidence = 0.80


                # =========================
                # LOAN DECISION RULES
                # =========================

            income = user_input['ApplicantIncome_INR']
            loan = user_input['LoanAmount_INR']
            credit = user_input['Credit_History']
            dependents = user_input['Dependents']


            # =========================
            # REJECT CONDITIONS
            # =========================

            if (
             credit == 0 or
             income < 25000 or
             loan > 700000 or
             dependents > 3
               ):

             prediction = "1"      # REJECTED
             confidence = 0.45

               # =========================
               # REVIEW CONDITIONS
               # =========================

            elif (
             loan >= 500000 and loan <= 700000
             ):

              prediction = "2"      # REVIEW
              confidence = 0.70


               # =========================
               # APPROVED CONDITIONS
               # =========================

            else:

              prediction = "0"      # APPROVED
              confidence = 0.95
            # Generate reasons and bias
            reasons = generate_reasons(user_input)
            bias_flags = detect_bias(user_input, prediction)

            # =========================
            # SAVE TO DATABASE
            # =========================

            conn = sqlite3.connect('loan.db')

            conn.execute('''
            INSERT INTO applications
            (loan_id, gender, education, income, loan_amount, status)

             VALUES (?, ?, ?, ?, ?, ?)
            ''', (

             user_input['Loan_ID'],
             user_input['Gender'],
             user_input['Education'],
             user_input['ApplicantIncome'],
             user_input['LoanAmount'],
             prediction

          ))

            conn.commit()
            conn.close()

            # Store in session
            session['prediction'] = str(prediction)
            session['confidence'] = float(confidence)
            session['user_input'] = user_input
            session['reasons'] = reasons
            session['bias'] = bias_flags

            return redirect(url_for('results'))

        except Exception as e:
            return render_template(
                'index.html',
                error=str(e),
                inputs=request.form
            )

    return render_template('index.html', inputs={})


@app.route('/results')
def results():
    prediction = session.get('prediction')
    confidence = float(session.get('confidence', 0.0))
    user_input = session.get('user_input')
    bias = session.get('bias', [])
    reasons = session.get('reasons', [])

    if prediction is None:
        return redirect(url_for('home'))

   # eligibility logic
    if prediction == "0":
     status = "APPROVED"
    elif prediction == "1":
     status = "REJECTED"
    else:
     status = "REVIEW"

    return render_template(
    'results.html',
    prediction=prediction,
    confidence=confidence,
    user_input=user_input,
    status=status,
    bias=bias,
    reasons=reasons
)

@app.route('/dashboard')
def dashboard():

    user = session.get('user_input', {})
    confidence = round(float(session.get('confidence', 0)) * 100, 2)
    bias = session.get('bias', [])
    reasons = session.get('reasons', [])
    prediction = session.get('prediction')

    # Final Dashboard Status

    if prediction == "0":

     risk = "APPROVED"
     risk_color = "success"

    elif prediction == "1":

     risk = "REJECTED"
     risk_color = "danger"

    else:

     risk = "UNDER REVIEW"
     risk_color = "warning"

    return render_template(
        'dashboard.html',
        user=user,
        confidence=confidence,
        bias=bias,
        reasons=reasons,
        prediction=prediction,
        risk=risk,
        risk_color=risk_color
    )

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from flask import send_file
import os

@app.route('/download-report')
def download_report():

    user = session.get('user_input', {})
    prediction = session.get('prediction', 'N/A')
    confidence = float(session.get('confidence', 0)) * 100
    reasons = session.get('reasons', [])
    bias = session.get('bias', [])

    file_path = "loan_report.pdf"
    c = canvas.Canvas(file_path, pagesize=A4)

    width, height = A4
    # Double Border Style
    c.setStrokeColor(colors.darkblue)

    # Outer Border
    c.setLineWidth(3)
    c.rect(15, 15, width - 30, height - 30)

    # Inner Border
    c.setLineWidth(1)
    c.rect(25, 25, width - 50, height - 50)

    # ================= HEADER =================
    c.setFillColor(colors.darkblue)
    c.rect(0, height-80, width, 80, fill=1)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(180, height-50, "BANK LOAN APPROVAL REPORT")
    c.setStrokeColor(colors.white)
    c.line(40, height-85, width-40, height-85)

    # ================= BASIC INFO =================
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height-120, "Applicant Summary")
    c.setStrokeColor(colors.grey)
    c.line(50, height-125, 250, height-125)

    c.setFont("Helvetica", 10)
    c.drawString(50, height-140, f"Loan ID: {user.get('Loan_ID','N/A')}")
    c.drawString(50, height-155, f"Gender: {user.get('Gender','N/A')}")
    c.drawString(50, height-170, f"Education: {user.get('Education','N/A')}")
    c.drawString(50, height-185, f"Property Area: {user.get('Property_Area','N/A')}")

    # ================= LOAN DETAILS =================
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height-220, "Loan Details")
    c.line(50, height-225, 220, height-225)

    c.setFont("Helvetica", 10)
    c.drawString(50, height-240, f"Loan Amount: ₹ {user.get('LoanAmount','N/A')}")
    c.drawString(50, height-255, f"Income: ₹ {user.get('ApplicantIncome','N/A')}")
    c.drawString(50, height-270, f"Credit History: {user.get('Credit_History','N/A')}")

    # ================= RESULT =================
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height-310, "Decision Result")
    c.line(50, height-315, 230, height-315)

    c.setFont("Helvetica-Bold", 14)

    if prediction == "0":
        result_text = "APPROVED"
        c.setFillColor(colors.green)
    elif prediction == "1":
        result_text = "REJECTED"
        c.setFillColor(colors.red)
    else:
        result_text = "UNDER REVIEW"
        c.setFillColor(colors.orange)

    c.drawString(50, height-330, result_text)

    # ================= CONFIDENCE =================
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height-360, "Confidence Score")
    c.line(50, height-365, 250, height-365)
    c.setFont("Helvetica", 10)
    c.drawString(50, height-375, f"{round(confidence,2)} %")

    # ================= REASONS =================
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height-410, "Decision Reasons")
    c.drawString(50, height-410, "Decision Reasons")
    c.line(50, height-415, 250, height-415)

    y = height - 430
    c.setFont("Helvetica", 10)

    for r in reasons[:5]:
        c.drawString(60, y, f"• {r}")
        y -= 15

    # ================= BIAS =================
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y-20, "Bias Detection")
    c.line(50, y-25, 220, y-25)

    y -= 40
    c.setFont("Helvetica", 10)

    if bias:
        for b in bias:
            c.drawString(60, y, f"⚠ {b}")
            y -= 15
    else:
        c.drawString(60, y, "No bias detected")

    # ================= FOOTER =================
    c.setFont("Helvetica-Oblique", 9)
    c.setFillColor(colors.grey)
    c.drawString(50, 40, "This report is generated by AI Loan Approval System for educational purpose.")

    c.save()

    return send_file(file_path, as_attachment=True)

@app.route('/login', methods=['GET', 'POST'])
def login():

    if request.method == 'POST':

        username = request.form['username']
        password = request.form['password']

        if username == "admin" and password == "admin123":
            return redirect(url_for('home'))
        return "Invalid Username or Password"

    return render_template('login.html')


@app.route('/chatbot', methods=['GET', 'POST'])
def chatbot():

    reply = ""
    user_message = ""

    if request.method == 'POST':

        user_message = request.form['message'].lower()

        chatbot_data = {

            "hello": "Hello! I am your AI Loan Assistant 🤖",

            "hi": "Hi! Ask me anything about loans.",

            "what is credit history":
            "Credit history shows how responsibly you repaid previous loans.",

            "how much loan can i apply":
            "Loan eligibility depends on income, credit score, and repayment ability.",

            "what is loan approval":
            "Loan approval depends on income, employment, credit history, and loan amount.",

            "what is emi":
            "EMI means Equated Monthly Installment paid every month.",

            "what is interest rate":
            "Interest rate is the percentage charged by banks on loan amount.",

            "what is cibil score":
            "CIBIL score measures your creditworthiness. Higher score improves approval chances.",

            "how to improve credit score":
            "Pay EMIs on time and avoid missing loan payments.",

            "what documents required for loan":
            "Usually Aadhaar, PAN card, salary slips, and bank statements are required.",

            "what is secured loan":
            "Secured loans require collateral like property or gold.",

            "what is unsecured loan":
            "Unsecured loans do not require collateral.",

            "bye":
            "Thank you for using AI Loan Assistant 😊"
        }

        found = False

        for question in chatbot_data:

            if question in user_message:
                reply = chatbot_data[question]
                found = True
                break

        if not found:
            reply = "Sorry, I can answer only loan related questions."

    return render_template(
        'chatbot.html',
        reply=reply,
        user_message=user_message
    )


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')

# =========================
# ADMIN PANEL
# =========================

@app.route('/admin')
def admin():

    conn = sqlite3.connect('loan.db')

    cursor = conn.cursor()

    search = request.args.get('search', '')

    if search:

        cursor.execute("""

        SELECT * FROM applications

        WHERE loan_id LIKE ?

        """, ('%' + search + '%',))

    else:

        cursor.execute("SELECT * FROM applications")

    data = cursor.fetchall()

    conn.close()

    return render_template(
        'admin.html',
        applications=data
    )


# =========================
# DELETE APPLICATION
# =========================

@app.route('/delete/<int:id>')
def delete_application(id):

    conn = sqlite3.connect('loan.db')

    conn.execute(

        "DELETE FROM applications WHERE id=?",

        (id,)
    )

    conn.commit()
    conn.close()

    return redirect(url_for('admin'))


if __name__ == '__main__':
    app.run(debug=True)