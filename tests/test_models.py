import unittest
import tempfile
from pathlib import Path
import tensorflow as tf
from spinalzf.models import build_model,MODEL_NAMES
from spinalzf.complexity import model_complexity
class ModelTests(unittest.TestCase):
    def test_all_models(self):
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                tf.keras.backend.clear_session()
                m=build_model(name,32,8,8)
                p=m(tf.zeros((1,32,32,3)),training=False)
                self.assertEqual(tuple(p.shape),(1,32,32,1))
                self.assertTrue(tf.reduce_all((p>=0)&(p<=1)).numpy())
                self.assertGreater(model_complexity(m)["parameters"],0)
    def test_serialization(self):
        with tempfile.TemporaryDirectory() as t:
            m=build_model("full",32,8,8)
            x=tf.random.uniform((1,32,32,3),seed=1)
            m.save(Path(t)/"model.keras")
            loaded=tf.keras.models.load_model(Path(t)/"model.keras",compile=False)
            self.assertLess(tf.reduce_max(tf.abs(m(x)-loaded(x))).numpy(),1e-6)
if __name__=="__main__":unittest.main()
