import React from 'react';

export default function LoadingAnimation() {
  return (
    <div className="flex flex-col items-center justify-center p-12 space-y-6">
      <div className="relative w-24 h-24">
        {/* Central Planet */}
        <div className="absolute inset-0 m-auto w-12 h-12 bg-gray-200 rounded-full shadow-inner overflow-hidden border border-gray-300">
           <div className="w-full h-full opacity-30 animate-shimmer"></div>
        </div>
        
        {/* Orbit Path */}
        <div className="absolute inset-0 m-auto w-full h-full rounded-full border border-dashed border-blue-200 animate-spin" style={{ animationDuration: '4s' }}>
          {/* Satellite */}
          <div className="absolute top-0 left-1/2 transform -translate-x-1/2 -translate-y-1/2 w-4 h-4 bg-gradient-to-br from-blue-500 to-cyan-400 rounded-full shadow-[0_0_15px_rgba(10,132,255,0.6)]" />
        </div>
      </div>
      <div className="text-center">
        <h3 className="text-lg font-bold text-gray-800 animate-pulse">Aligning Coordinate Systems</h3>
        <p className="text-sm text-gray-500 mt-1">Executing DINOv2 and SuperPoint...</p>
      </div>
    </div>
  );
}
