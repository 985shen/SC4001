"""Checks evaluation arithmetic and reject corrupted exports"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.common import CLASS_NAMES, write_csv, write_json
from src.evaluate import metrics, transitions, complementarity, load_export, aggregate
from src.models.classifier import EmotionClassifier


class EvaluationTests(unittest.TestCase):
    def test_metrics_include_missing_class_and_zero_precision(self):
        overall, classes = metrics(np.array([0,0,1,2,3,4]),np.array([0,1,1,2,2,4]))
        self.assertAlmostEqual(overall['accuracy'],4/6)
        self.assertEqual(classes[3]['f1'],0)
        self.assertAlmostEqual(overall['macro_recall'],.7)
        self.assertAlmostEqual(overall['macro_f1'],(.6666666666666666+.6666666666666666+.6666666666666666+0+1)/5)

    def test_corrections_and_regressions_reconcile_with_accuracy(self):
        truth=np.array([0,1,2,3,4,0])
        base=np.array([0,0,2,0,4,1])
        fused=np.array([1,1,2,3,4,0])
        rows=transitions(truth,base,fused)
        self.assertEqual(rows[0]['corrections'],3)
        self.assertEqual(rows[0]['regressions'],1)
        self.assertEqual(rows[0]['net_correct'],int((fused==truth).sum()-(base==truth).sum()))
        for key in ['support','corrections','regressions','net_correct']:
            self.assertEqual(rows[0][key],sum(r[key] for r in rows[1:]))

    def test_all_groups_and_empty_group(self):
        truth=np.array([0,1,2,3])
        audio=np.array([0,1,0,0]); text=np.array([0,0,2,0]); fusion=np.array([0,1,2,3])
        rows=complementarity(truth,audio,text,fusion)
        self.assertEqual([r['count'] for r in rows],[1,1,1,1])
        self.assertEqual([r['fusion_accuracy'] for r in rows],[1,1,1,1])
        empty=complementarity(truth,truth,truth,truth)
        self.assertIsNone(empty[-1]['fusion_accuracy'])

    def test_sample_std_not_pooled_scores(self):
        rows=aggregate([{'m':'audio','f1':.2},{'m':'audio','f1':.4},{'m':'audio','f1':.6}],['m'],['f1'])
        self.assertAlmostEqual(rows[0]['f1_mean'],.4)
        self.assertAlmostEqual(rows[0]['f1_sample_std'],.2)

    def test_export_alignment_and_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pred.csv'
            expected={'a':{'label':0,'session':5},'b':{'label':1,'session':5}}
            rows=[]
            for uid,label in [('b',1),('a',0)]:
                rows.append({'utterance_id':uid,'true_label':label,'session':5,'predicted_label':label,
                             **{f'prob_{name}':float(i==label) for i,name in enumerate(CLASS_NAMES)}})
            write_csv(path,rows); write_json(path.with_suffix('.metadata.json'),{'seed':42})
            pred,_=load_export(path,expected,{'seed':42})
            self.assertEqual(pred.tolist(),[0,1])
            with self.assertRaises(ValueError): load_export(path,expected,{'seed':123})
            for corrupt in [rows+[rows[0]],rows[:1],
                            [{**rows[0],'true_label':0},rows[1]],
                            [{**rows[0],'prob_angry':float('nan')},rows[1]],
                            [{**rows[0],'predicted_label':0},rows[1]]]:
                write_csv(path,corrupt)
                with self.assertRaises(ValueError): load_export(path,expected,{'seed':42})

    def test_end_to_end_nine_checkpoint_analysis(self):
        import torch
        from src.common import read_json, setup
        from src.data.feature_dataset import FeatureCache, make_manifest
        from src.experiments import run_suite
        from src.predict import export_predictions
        from src.evaluate import evaluate, read_csv
        setup()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            records=[]
            for session in range(1,6):
                for label in range(5):
                    records.append({'utterance_id':f'Ses{session:02d}F_synthetic_{label:03d}',
                                    'session':session,'label':label,
                                    'audio_embedding':torch.randn(1024),'text_embedding':torch.randn(768)})
            features=root/'features.pt'; torch.save(records,features)
            cache=FeatureCache(features); manifest=make_manifest(cache)
            split=root/'session_split.json'; write_json(split,manifest)
            for partition in ['train','test']:
                ids=manifest['partitions'][partition]['utterance_ids']
                write_csv(root/f'{partition}.csv',[{'utterance_id':uid,
                    'session':int(cache.sessions[cache.index[uid]]),
                    'label':int(cache.labels[cache.index[uid]])} for uid in ids])
            suite={'models':['audio','text','fusion'],'training':{'max_epochs':1,'patience':1},
                   'grid':{'learning_rate':[.001],'dropout':[.3],'class_weighted':[False]},
                   'tuning_seed':42,'reporting_seeds':[42,123,2026]}
            config_path=root/'suite.json'; write_json(config_path,suite)
            originals=root/'originals'
            run_suite(features,split,config_path,originals)
            chosen=read_json(originals/'selected_models.json')
            for model,entry in chosen['models'].items():
                for run in entry['runs']:
                    export_predictions(originals/run['checkpoint'],cache,'test',
                        root/f'predictions/{model}_seed{run["seed"]}_test.csv')
            output=root/'analysis'
            result=evaluate(originals/'selected_models.json',root/'predictions',output,split)
            self.assertEqual(result['test_utterances'],5)
            self.assertEqual(len(result['models']),3)
            #report=(output/'REPORT_EVALUATION.md').read_text()
            #self.assertIn('No capacity-matched control was trained', report)
            #self.assertNotIn('20 additional training runs', report)
            self.assertEqual(len(read_csv(output/'test_runs.csv')),9)
            self.assertEqual(len(read_csv(output/'per_class_runs.csv')),45)
            self.assertEqual(len(read_csv(output/'confusion_matrices.csv')),225)
            groups=read_csv(output/'complementarity.csv')
            for seed in [42,123,2026]:
                rows=[r for r in groups if int(r['seed'])==seed]
                self.assertEqual(sum(int(r['count']) for r in rows),5)
            from visualisation.style import setup as setup_style
            from visualisation.evaluation_analysis import generate
            setup_style()
            files=generate(root/'figures',result,read_csv(output/'corrections_regressions.csv'),groups)
            self.assertEqual(len(files),6)
            with self.assertRaises(FileExistsError):
                evaluate(originals/'selected_models.json',root/'predictions',output,split)
            # A different checkpoint cannot silently be paired with an old export.
            original=originals/chosen['models']['audio']['runs'][0]['checkpoint']
            original.write_bytes(original.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'metadata mismatch'):
                evaluate(originals/'selected_models.json',root/'predictions',root/'invalid',split)


if __name__=='__main__': unittest.main()
