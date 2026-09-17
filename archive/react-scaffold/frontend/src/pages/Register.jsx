import React, { useState } from 'react';
import { Layers } from 'lucide-react';
import { registerImages } from '../utils/api';
import ImageUpload from '../components/ImageUpload';
import ResultsPanel from '../components/ResultsPanel';
import LoadingAnimation from '../components/LoadingAnimation';

export default function Register() {
  const [sourceFile, setSourceFile] = useState(null);
  const [sourcePreview, setSourcePreview] = useState(null);
  const [referenceFile, setReferenceFile] = useState(null);
  const [referencePreview, setReferencePreview] = useState(null);
  
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  
  // Params
  const [clahe, setClahe] = useState(3.0);
  const [ransac, setRansac] = useState(3.0);
  const [mcDropout, setMcDropout] = useState(false);
  const [hierarchical, setHierarchical] = useState(false);
  const [denseFallback, setDenseFallback] = useState(true);

  const handleRun = async () => {
    if (!sourceFile || !referenceFile) return;
    
    setLoading(true);
    setResult(null);
    setError(null);
    
    try {
      const data = await registerImages(sourceFile, referenceFile, {
        clahe_clip: clahe,
        ransac_thresh: ransac,
        enable_mc_dropout: mcDropout,
        enable_hierarchical: hierarchical,
        enable_dense_fallback: denseFallback
      });
      setResult(data);
    } catch (err) {
      setError(err.message || 'Registration failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="animate-fade-slide-up max-w-5xl mx-auto space-y-8">
      <div className="text-center max-w-2xl mx-auto mb-8">
        <h1 className="text-3xl font-extrabold text-gray-900 tracking-tight mb-3">Register Custom Pair</h1>
        <p className="text-gray-600">Upload any lunar source image and reference basemap to run the registration pipeline locally.</p>
      </div>

      <div className="glass p-6 md:p-8">
        <div className="grid md:grid-cols-2 gap-8 mb-8">
          <ImageUpload 
            label="1. Source Image (e.g. OHRC / TMC-2)" 
            onImageSelect={(file, url) => { setSourceFile(file); setSourcePreview(url); }}
            preview={sourcePreview}
          />
          <ImageUpload 
            label="2. Reference Basemap (e.g. QuickMap)" 
            onImageSelect={(file, url) => { setReferenceFile(file); setReferencePreview(url); }}
            preview={referencePreview}
          />
        </div>

        {/* Parameters */}
        <div className="bg-gray-50 rounded-xl p-5 border border-gray-100 mb-8">
          <h3 className="font-semibold text-gray-800 mb-4 flex items-center gap-2">
            <Layers size={18} className="text-blue-500" />
            Pipeline Parameters
          </h3>
          <div className="grid md:grid-cols-2 gap-6">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">CLAHE Clip Limit ({clahe})</label>
              <input type="range" min="1.0" max="8.0" step="0.5" value={clahe} onChange={(e) => setClahe(parseFloat(e.target.value))} className="w-full accent-blue-500" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">RANSAC Threshold ({ransac}px)</label>
              <input type="range" min="1.0" max="10.0" step="0.5" value={ransac} onChange={(e) => setRansac(parseFloat(e.target.value))} className="w-full accent-blue-500" />
            </div>
          </div>
          <div className="flex flex-wrap gap-6 mt-6">
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={mcDropout} onChange={(e) => setMcDropout(e.target.checked)} className="rounded text-blue-600 focus:ring-blue-500 w-4 h-4" />
              <span className="text-sm font-medium text-gray-700">MC Dropout Uncertainty</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={hierarchical} onChange={(e) => setHierarchical(e.target.checked)} className="rounded text-blue-600 focus:ring-blue-500 w-4 h-4" />
              <span className="text-sm font-medium text-gray-700">Hierarchical (256→1024)</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={denseFallback} onChange={(e) => setDenseFallback(e.target.checked)} className="rounded text-blue-600 focus:ring-blue-500 w-4 h-4" />
              <span className="text-sm font-medium text-gray-700">Dense Fallback</span>
            </label>
          </div>
        </div>

        <button
          onClick={handleRun}
          disabled={!sourceFile || !referenceFile || loading}
          className={`w-full py-4 rounded-xl font-bold text-lg text-white shadow-lg transition-all ${
            (!sourceFile || !referenceFile || loading) 
              ? 'bg-gray-300 cursor-not-allowed shadow-none' 
              : 'bg-gradient-to-r from-blue-600 to-cyan-500 hover:-translate-y-0.5 hover:shadow-blue-500/30'
          }`}
        >
          {loading ? 'Processing...' : 'Run Registration Engine'}
        </button>
      </div>

      {loading && (
        <div className="glass mt-8 p-8">
          <LoadingAnimation />
        </div>
      )}

      {error && !loading && (
        <div className="mt-8 p-6 bg-red-50 border border-red-200 rounded-xl text-red-700 animate-fade-slide-up">
          <h3 className="font-bold mb-1">Execution Failed</h3>
          <p className="text-sm">{error}</p>
        </div>
      )}

      {result && !loading && <ResultsPanel result={result} />}
    </div>
  );
}
