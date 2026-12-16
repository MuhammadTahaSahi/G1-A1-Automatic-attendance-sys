import json
import tempfile
import unittest
from pathlib import Path
from sg5_attendance.evaluate import replay, compare, read_rows, Policy, roster, parse
from sg5_attendance.mock import frame, track


class Validation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_controls(self):
        for case in ('sustained','brief','weak','unknown','unlisted','missing','gap',
                     'fragment','duplicate','reentry','slow','incorrect','cached'):
            for label in ('primary','backup'):
                with self.subTest(case=case, policy=label):
                    folder = self.root/(case+label)
                    folder.mkdir()
                    path = folder/'tracks.jsonl'
                    policy = Policy(**json.loads((Path(__file__).parents[1]/'midterm'/
                                                  'policies'/(label+'.json')).read_text()))
                    length = 5 if case=='brief' else 20 if case=='slow' else 130 if case=='reentry' else 64
                    with path.open('w') as f:
                        for i in range(length):
                            t = i*(250 if case=='slow' else 60)
                            if case=='gap' and i>=32:
                                t += 2100
                            if case=='reentry' and i>=65:
                                t += 300000
                            second = (case=='fragment' and i>=32) or (case=='reentry' and i>=65)
                            who = {'unknown':None,'unlisted':'Z','incorrect':'B'}.get(case,'A')
                            obs = track(2 if second else 1,who,i+1,t,
                                        first=(1920 if case=='fragment' else 303900) if second else 0,
                                        confidence=.5 if case=='weak' else .95)
                            msg = frame(i+int(case=='missing' and i>=32),[obs],t)
                            f.write(json.dumps(msg)+'\n')
                            if case=='duplicate' and i==2:
                                f.write(json.dumps(msg)+'\n')
                    run = replay(path,{'A':'One','B':'Two'},policy,folder,label)
                    a,b = run['students']
                    self.assertEqual(a['present'],case in ('sustained','fragment','duplicate','reentry','cached')
                                     or (case=='slow' and label=='backup'))
                    self.assertEqual(b['present'],case=='incorrect')
                    self.assertEqual(run['retransmissions_ignored'],int(case=='duplicate'))
                    self.assertTrue(run['unique_rows'])
                    if case in ('gap','missing','reentry'):
                        self.assertEqual(a['resets'],1)

    def test_scores(self):
        def data(labels):
            return {str(i):{'status':s} for i,s in enumerate(labels)}
        p,a = 'Present','Absent'
        scores = compare(data([p,a,p,a,a]),data([p,a,a,p,'Unresolved']),self.root)
        for k in ('TP','TN','FP','FN','excluded'):
            self.assertEqual(scores[k],1)
        for k in ('accuracy','precision','recall','specificity','F1'):
            self.assertEqual(scores[k],.5)
        self.assertIsNone(compare(data([a]),data([a]),self.root)['precision'])
        self.assertIsNone(compare(data([a]),data(['Unresolved']),self.root)['accuracy'])

    def test_invalid_lists(self):
        path = self.root/'manual.csv'
        for body in ('','A,Present,x,t\nA,Absent,x,t','B,Present,x,t','A,yes,x,t',
                     'A,Present,y,t','A,Present,x,y','A,Present,x'):
            path.write_text('student_id,status,session_id,scope\n'+body)
            with self.assertRaises(ValueError):
                read_rows(path,{'A'},'x','t',True)
        with self.assertRaises(ValueError):
            roster([dict(student_id='A',name='One')]*2)
        with self.assertRaises(ValueError):
            parse(b'{"A":"a","A":"b"}')
