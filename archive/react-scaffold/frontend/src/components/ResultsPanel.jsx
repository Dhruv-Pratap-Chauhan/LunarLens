import React, { useState } from 'react';
import BeforeAfter from './BeforeAfter';

export default function ResultsPanel({ result }) {
  const [activeTab, setActiveTab] = useState('correspondences');
  
  if (!result) return null;

  const tabs = [
    { id: 'correspondences', label: 'Correspondences' },
    { id: 'beforeAfter', label: 'Before / After' },
    { id: 'overlay', label: 'Blend Overlay' },
    { id: 'details', label: 'JSON Report' }
  ];

  return (
    <div className="glass mt-8 overflow-hidden animate-fade-slide-up">
      {/* Metrics Header */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-px bg-gray-200">
        <div className="bg-white/60 p-4">
          <p className="text-xs font-bold text-gray-500 uppercase tracking-wider mb-1">RMSE Error</p>
          <p className={`text-2xl font-black ${result.metrics.rmse < 0.5 ? 'text-green-500' : 'text-blue-600'}`}>
            {result.metrics.rmse.toFixed(3)} px
          </p>
        </div>
        <div className="bg-white/60 p-4">
          <p className="text-xs font-bold text-gray-500 uppercase tracking-wider mb-1">Inliers</p>
          <p className="text-2xl font-black text-gray-900">{result.metrics.inlier_match_count}</p>
        </div>
        <div className="bg-white/60 p-4">
          <p className="text-xs font-bold text-gray-500 uppercase tracking-wider mb-1">Inlier Ratio</p>
          <p className="text-2xl font-black text-gray-900">{(result.metrics.inlier_ratio * 100).toFixed(1)}%</p>
        </div>
        <div className="bg-white/60 p-4">
          <p className="text-xs font-bold text-gray-500 uppercase tracking-wider mb-1">Latency</p>
          <p className="text-2xl font-black text-gray-900">{result.metrics.processing_time.toFixed(2)} s</p>
        </div>
      </div>

      {/* Tabs */}
      <div className="border-b border-gray-200 px-2 flex overflow-x-auto">
        {tabs.map(tab => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`px-4 py-3 text-sm font-semibold whitespace-nowrap border-b-2 transition-colors ${
              activeTab === tab.id ? 'border-blue-500 text-blue-600' : 'border-transparent text-gray-500 hover:text-gray-700'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Content */}
      <div className="p-4 bg-gray-50/50">
        {activeTab === 'correspondences' && result.match_image && (
          <img src={`data:image/png;base64,${result.match_image}`} alt="Matches" className="w-full rounded-lg shadow-sm" />
        )}
        
        {activeTab === 'beforeAfter' && result.warped_image && (
           <BeforeAfter 
             before={`data:image/png;base64,${result.report?.reference_raw || result.overlay_image}`} // Hack: reference image normally isn't returned raw in JSON to save bandwidth, using overlay or if available
             after={`data:image/png;base64,${result.warped_image}`} 
           />
        )}
        
        {activeTab === 'overlay' && result.overlay_image && (
          <img src={`data:image/png;base64,${result.overlay_image}`} alt="Overlay" className="w-full rounded-lg shadow-sm" />
        )}
        
        {activeTab === 'details' && (
          <pre className="bg-gray-900 text-gray-100 p-4 rounded-lg overflow-x-auto text-xs font-mono">
            {JSON.stringify(result.report, null, 2)}
          </pre>
        )}

        {!result.homography && (
          <div className="p-8 text-center bg-red-50 rounded-lg border border-red-100">
            <h3 className="text-red-700 font-bold mb-2">Registration Failed</h3>
            <p className="text-red-600 text-sm">Could not find a valid geometric transformation between these images.</p>
          </div>
        )}
      </div>
    </div>
  );
}
