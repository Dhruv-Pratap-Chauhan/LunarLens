import React from 'react';
import { Link } from 'react-router-dom';

export default function NotFound() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center px-4 animate-fade-slide-up">
      <div className="text-9xl mb-8">🌑</div>
      <h1 className="text-4xl font-extrabold text-gray-900 tracking-tight mb-4">Houston, we have a problem.</h1>
      <p className="text-xl text-gray-600 mb-8 max-w-md">
        The page you are looking for has drifted into deep space and cannot be located on our star charts.
      </p>
      <Link
        to="/"
        className="inline-flex items-center justify-center px-8 py-3 bg-blue-600 hover:bg-blue-700 text-white rounded-xl font-bold transition-colors shadow-lg shadow-blue-500/30"
      >
        Return to Base
      </Link>
    </div>
  );
}
