"""Create the fixed English development set. Never imported by the learner."""
import json
from pathlib import Path


def build():
    groups = {
        "recall": [
            ("My name is {a}.|What is my name?", "June", "Mark"),
            ("My dog is called {a}.|What is my dog's name?", "Finn", "Rex"),
            ("I live in {a}.|Where do I live?", "Rome", "Lima"),
            ("My bike is {a}.|What color is my bike?", "red", "blue")],
        "distractor": [
            ("My mug is {a}.|My bowl is {b}.|What color is my mug?", "pink", "gray"),
            ("My sister is {a}.|My cousin is {b}.|Who is my sister?", "Ada", "Eve"),
            ("My bag is in the {a}.|My coat is in the {b}.|Where is my bag?", "hall", "kitchen"),
            ("My cat is {a}.|My dog is {b}.|Which one is my dog?", "Max", "Sam")],
        "update": [
            ("I live in {b}.|I moved to {a}.|Where do I live now?", "Oslo", "Bern"),
            ("My code is {b}.|Correction, it is {a}.|What is my code?", "ten", "six"),
            ("Call me {b}.|Actually, call me {a}.|What is my name now?", "Lee", "Joe"),
            ("My hat was {b}.|I dyed it {a}.|What color is it now?", "green", "white")],
        "pronoun": [
            ("I have a {a} cat.|What color is it?", "black", "white"),
            ("My brother lives in {a}.|Where does he live?", "Paris", "Tokyo"),
            ("My aunt is a {a}.|What is her job?", "doctor", "pilot"),
            ("The ball is in the {a}.|Where is it?", "box", "yard")],
        "paraphrase": [
            ("I like {a} best.|What is my favorite fruit?", "pear", "apple"),
            ("My home town is {a}.|Which town am I from?", "York", "Nice"),
            ("I go by {a}.|What should you call me?", "Kim", "Jan"),
            ("The key belongs to {a}.|Who owns the key?", "Ian", "Ben")],
        "unknown": [
            ("My dog is brown.|What color is my {a}?", "cat", "car"),
            ("I live in Spain.|Where does {a} live?", "Tim", "Jo"),
            ("My bag is small.|What color is my {a}?", "bag", "hat"),
            ("I like coffee.|What is my {a}?", "name", "age")]
    }
    rows=[]
    for category, group in groups.items():
        for i,(text,x,y) in enumerate(group):
            for k,(a,b) in enumerate([(x,y),(y,x)]):
                answer = b if category=='distractor' and i==3 else a
                if category=='unknown':
                    answer='unknown'
                rows.append(dict(id=f'{category}-{i}-{k}',category=category,
                                 turns=text.format(a=a,b=b).split('|'),answer=answer))
    return rows


if __name__ == '__main__':
    dest=Path(__file__).resolve().parents[1]/'eval'/'english_v1.jsonl'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(''.join(json.dumps(row)+'\n' for row in build()), encoding='utf8')
