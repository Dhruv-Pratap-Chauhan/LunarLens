import React, { useState } from 'react';
import { runQuickDemo } from '../utils/api';
import ResultsPanel from '../components/ResultsPanel';
import LoadingAnimation from '../components/LoadingAnimation';
import { Play } from 'lucide-react';

export default function QuickDemo() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleRun = async () => {
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const data = await runQuickDemo();
      setResult(data);
    } catch (err) {
      setError(err.message || 'Demo failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="animate-fade-slide-up max-w-4xl mx-auto space-y-8">
      <div className="text-center">
        <h1 className="text-3xl font-extrabold text-gray-900 mb-4">One-Click Demo</h1>
        <p className="text-gray-600 mb-8 max-w-2xl mx-auto">
          Test the registration engine instantly using a pre-packaged Chandrayaan-2 OHRC sample image and a synthetic lunar basemap.
        </p>
        
        <button
          onClick={handleRun}
          disabled={loading}
          className={`inline-flex items-center gap-2 px-10 py-4 rounded-xl font-bold text-lg text-white shadow-xl transition-all ${
            loading 
              ? 'bg-gray-400 cursor-not-allowed shadow-none' 
              : 'bg-gradient-to-r from-blue-600 to-cyan-500 hover:-translate-y-1 hover:shadow-blue-500/40'
          }`}
        >
          {loading ? 'Executing Pipeline...' : (
            <>
              <Play size={22} fill="currentColor" />
              Launch Quick Demo
            </>
          )}
        </button>
      </div>

      {loading && (
        <div className="glass mt-8 p-8">
          <LoadingAnimation />
        </div>
      )}

      {error && !loading && (
        <div className="mt-8 p-6 bg-red-50 border border-red-200 rounded-xl text-red-700">
          <h3 className="font-bold mb-1">Demo Failed</h3>
          <p className="text-sm">{error}</p>
        </div>
      )}

      {result && !loading && <ResultsPanel result={result} />}
    </div>
  );
}
