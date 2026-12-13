def answer_question(question, budgets, savings, forecast, anomalies):
    q = question.lower()

    if any(x in q for x in ("saving", "target", "goal")):
        return f"Your suggested monthly savings target is ${savings:,.2f}. Check that it fits your income and essential expenses."

    if any(x in q for x in ("budget", "limit")):
        if budgets.empty:
            return "There is not enough transaction history to suggest category budgets."
        return "\n".join(f"{name}: ${value:,.2f}/month" for name, value in budgets.items())

    if any(x in q for x in ("leak", "anomaly", "spike", "unusual")):
        return "No unusual category spikes detected." if anomalies.empty else anomalies.to_string(index=False)

    if any(x in q for x in ("forecast", "projection", "month-end")):
        if not forecast:
            return "There is not enough data to create a forecast."
        return f"Projected spending for {forecast['month']}: ${forecast['projected']:,.2f}; recorded so far: ${forecast['actual']:,.2f}."

    return "I can answer questions about your savings target, category budgets, unusual spending and month-end forecast."
